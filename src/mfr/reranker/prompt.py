"""Turn a customer's history and 50 candidates into one prompt with one score position per candidate."""
from dataclasses import dataclass

import numpy as np

SYSTEM = "You are a fashion store assistant. You judge which products a shopper will buy in the next week."
ARROW = " ->"


@dataclass
class ItemText:
    """Short attribute strings for every article."""

    lines: list[str]

    @classmethod
    def from_articles(cls, arts) -> "ItemText":
        out = []
        for r in arts.select("prod_name", "colour_group_name", "graphical_appearance_name", "product_type_name",
                             "index_group_name").iter_rows():
            name, colour, pattern, kind, group = (str(x) for x in r)
            pattern = "" if pattern == "Solid" else f" {pattern.lower()}"
            out.append(f"{colour}{pattern} {kind} '{name[:24]}', {group}")
        return cls(out)


def build(tokenizer, text: ItemText, hist_items: np.ndarray, hist_days: np.ndarray, age: float, asof: int,
          cands: np.ndarray, max_hist: int = 8) -> tuple[list[int], list[int]]:
    """Returns token ids and the index of the last token of each candidate line.

    The model reads the ranker's order, so position carries the ranker's opinion. The score for candidate i is
    logit(" yes") - logit(" no") at the end of line i.
    """
    who = "Shopper" if not np.isfinite(age) else f"Shopper aged {int(age)}"
    seen = [(int(i) - 1, int(d)) for i, d in zip(hist_items[::-1], hist_days[::-1], strict=True) if i > 0][:max_hist]
    past = "\n".join(f"- {text.lines[i]}, {asof - d}d ago" for i, d in seen) or "- none yet"
    head = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{who}. Recent purchases, newest first:\n{past}\n"
            "For each candidate product below, answer yes if the shopper will buy it, otherwise no.<|im_end|>\n"
            "<|im_start|>assistant\n")
    ids = tokenizer(head, add_special_tokens=False)["input_ids"]
    lines = tokenizer([text.lines[c] + ARROW for c in cands], add_special_tokens=False)["input_ids"]
    newline = tokenizer("\n", add_special_tokens=False)["input_ids"]
    ends = []
    for line in lines:
        ids = ids + line
        ends.append(len(ids) - 1)
        ids = ids + newline
    return ids, ends
