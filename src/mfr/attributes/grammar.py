"""Token-level grammar that only lets the model write JSON matching the schema."""
import torch

from mfr.attributes.schema import Schema


class Grammar:
    """Fixed text with a choice of value in each field, compiled to token tries.

    Pieces are cut just before a space. Byte-level BPE tokenizers start a new word there, so each piece tokenizes the
    same way alone as it does inside the full string.
    """

    def __init__(self, tokenizer, schema: Schema, eos: int):
        enc = lambda s: tokenizer(s, add_special_tokens=False)["input_ids"]  # noqa: E731
        fields = list(schema.values)
        self.stages: list[dict] = []
        for i, f in enumerate(fields):
            head = ("{" if i == 0 else " ") + f'"{f}":'
            tail = "}" if i == len(fields) - 1 else ","
            self.stages.append(self._trie([enc(head)]))
            self.stages.append(self._trie([enc(f' "{v}"{tail}') for v in schema.values[f]]))
        self.stages.append({eos: {}})
        self.eos = eos

    @staticmethod
    def _trie(seqs: list[list[int]]) -> dict:
        root: dict = {}
        for s in seqs:
            node = root
            for t in s:
                node = node.setdefault(t, {})
        return root

    def allowed(self, generated: list[int]) -> list[int]:
        """Tokens that may follow what was generated so far."""
        stage, node = 0, self.stages[0]
        for t in generated:
            if stage == len(self.stages):
                return [self.eos]
            node = node[t]
            if not node:  # end of a piece
                stage += 1
                node = self.stages[stage] if stage < len(self.stages) else {}
        return list(node) if node else [self.eos]

    def forced(self, generated: list[int]) -> list[int]:
        """Tokens that must come next, up to the first real choice or the end."""
        out: list[int] = []
        while self.eos not in generated[-1:] + out[-1:]:
            nxt = self.allowed(generated + out)
            if len(nxt) > 1:
                break
            out += nxt
        return out


@torch.inference_mode()
def decode(model, x: dict, g: Grammar) -> list[list[int]]:
    """Greedy decoding under the grammar that runs the model only where there is a choice to make.

    Gives the same tokens as constrained `generate`, in far fewer steps: the keys and punctuation are known in advance,
    and so is the rest of a value once its first tokens rule out the others.
    """
    dev, mask = x["input_ids"].device, x["attention_mask"]
    n = len(mask)
    head = g.forced([])
    out = [list(head) for _ in range(n)]
    ids = torch.cat([x["input_ids"], torch.tensor([head] * n, device=dev, dtype=torch.long)], 1)
    mask = torch.cat([mask, mask.new_ones(n, len(head))], 1)
    rest = {k: v for k, v in x.items() if k not in ("input_ids", "attention_mask")}
    r = model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp(min=0), use_cache=True, **rest)
    logits = r.logits[:, -1]
    while True:
        new: list[list[int]] = []
        for b in range(n):
            if out[b][-1] == g.eos:
                new.append([])
                continue
            c = g.allowed(out[b])
            pick = c[int(logits[b, c].argmax())]
            new.append([pick, *g.forced(out[b] + [pick])])
            out[b] += new[-1]
        # Rows that have reached the end of the text need nothing more from the model
        new = [[] if o[-1] == g.eos else t for o, t in zip(out, new, strict=True)]
        w = max(map(len, new))
        if w == 0:
            return out
        # Rows move at different speeds, so pad on the right and hide the padding from later steps
        step = torch.tensor([t + [g.eos] * (w - len(t)) for t in new], device=dev)
        real = torch.tensor([[1] * len(t) + [0] * (w - len(t)) for t in new], device=dev, dtype=mask.dtype)
        pos = mask.sum(1, keepdim=True) + torch.arange(w, device=dev)
        mask = torch.cat([mask, real], 1)
        r = model(input_ids=step, attention_mask=mask, position_ids=pos, past_key_values=r.past_key_values, use_cache=True)
        logits = r.logits[torch.arange(n, device=dev), (real.sum(1) - 1).clamp(min=0)]
