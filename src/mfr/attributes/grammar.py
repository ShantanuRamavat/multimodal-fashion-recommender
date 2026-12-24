"""Token-level grammar that only lets the model write JSON matching the schema."""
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
