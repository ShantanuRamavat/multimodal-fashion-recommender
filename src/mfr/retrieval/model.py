"""Two-tower retrieval model."""
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class TowerConfig:
    dim: int = 128
    id_dim: int = 64
    meta_dim: int = 16
    hist_len: int = 20
    id_dropout: float = 0.25
    temperature: float = 0.05
    use_image: bool = True
    use_text: bool = True
    use_meta: bool = True
    use_history: bool = True
    use_id: bool = True
    logq: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


class ItemEncoder(nn.Module):
    """Product tower: ID, metadata, photo, text and recent sales. Any of them can be switched off."""

    def __init__(self, cfg: TowerConfig, n_items: int, meta_sizes: list[int], image, text, meta, extra=None):
        super().__init__()
        self.cfg = cfg
        self.id = nn.Embedding(n_items + 1, cfg.id_dim)  # last row = unknown product
        nn.init.normal_(self.id.weight, std=0.02)
        self.unknown = n_items
        self.meta = nn.ModuleList([nn.Embedding(s, cfg.meta_dim) for s in meta_sizes])
        self.register_buffer("meta_idx", meta, persistent=False)
        self.register_buffer("image", image, persistent=False)
        self.register_buffer("text", text, persistent=False)
        width = cfg.id_dim + 4
        if cfg.use_meta:
            width += cfg.meta_dim * len(meta_sizes)
        if cfg.use_image:
            self.image_proj = nn.Linear(image.shape[1], 96)
            width += 96
        if cfg.use_text:
            self.text_proj = nn.Linear(text.shape[1], 96)
            width += 96
        self.mlp = nn.Sequential(nn.Linear(width, 384), nn.GELU(), nn.LayerNorm(384), nn.Linear(384, cfg.dim))

    def forward(self, idx: torch.Tensor, state: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
        """`state` and `new` cover the whole catalog as of the current week."""
        cfg = self.cfg
        hide = new[idx]
        if self.training and cfg.id_dropout > 0:
            hide = hide | (torch.rand(len(idx), device=idx.device) < cfg.id_dropout)
        ids = torch.where(hide, self.unknown, idx) if cfg.use_id else torch.full_like(idx, self.unknown)
        st = state[idx] * (~hide)[:, None]
        parts = [self.id(ids), st, hide[:, None].float()]
        if cfg.use_meta:
            m = self.meta_idx[idx]
            parts += [emb(m[:, i]) for i, emb in enumerate(self.meta)]
        if cfg.use_image:
            parts.append(self.image_proj(self.image[idx].float()))
        if cfg.use_text:
            parts.append(self.text_proj(self.text[idx].float()))
        return self.mlp(torch.cat(parts, 1))


class TwoTower(nn.Module):
    def __init__(self, cfg: TowerConfig, n_items: int, meta_sizes: list[int], image, text, meta):
        super().__init__()
        self.cfg = cfg
        self.items = ItemEncoder(cfg, n_items, meta_sizes, image, text, meta)
        self.age = nn.Embedding(9, 16)
        self.month = nn.Embedding(12, 8)
        self.gap = nn.Embedding(12, cfg.dim)  # log-bucketed days since purchase
        self.pos = nn.Embedding(cfg.hist_len, cfg.dim)
        self.attn = nn.Sequential(nn.Linear(cfg.dim, 64), nn.Tanh(), nn.Linear(64, 2))
        self.mlp = nn.Sequential(nn.Linear(cfg.dim * 3 + 24 + 1, 384), nn.GELU(), nn.LayerNorm(384),
                                 nn.Dropout(0.1), nn.Linear(384, cfg.dim))

    def user(self, hist_vec, hist_mask, gap, age, month) -> torch.Tensor:
        """hist_vec [B, L, D] are raw item-encoder outputs; hist_mask is True where a purchase exists."""
        if not self.cfg.use_history:
            hist_mask = torch.zeros_like(hist_mask)
        x = hist_vec + self.gap(gap) + self.pos.weight
        w = self.attn(x).masked_fill(~hist_mask[..., None], -1e4).softmax(1) * hist_mask[..., None]
        pooled = torch.einsum("blh,bld->bhd", w, x).flatten(1)
        last = x[:, -1] * hist_mask[:, -1:]
        empty = (~hist_mask.any(1, keepdim=True)).float()
        z = torch.cat([pooled, last, self.age(age), self.month(month), empty], 1)
        return F.normalize(self.mlp(z), dim=1)

    @staticmethod
    def gap_bucket(days: torch.Tensor) -> torch.Tensor:
        return torch.log2(days.clamp(min=0).float() + 1).long().clamp(max=11)


def sampled_softmax(user, item, pos_ids, neg_ids, neg_item, log_expected, bought_key, n_items, tau):
    """In-batch plus uniform negatives, with the logQ correction.

    A popular product appears as a negative far more often than a rare one. Subtracting the log of its expected
    count in the batch removes that bias, so scores estimate preference instead of preference / popularity.
    `bought_key` (sorted row * n_items + item) masks negatives the customer really bought that week.
    """
    b = len(user)
    cand_ids = torch.cat([pos_ids, neg_ids])
    logits = user @ torch.cat([item, neg_item]).T / tau - log_expected[cand_ids][None]
    rows = torch.arange(b, device=user.device)
    keys = rows[:, None] * n_items + cand_ids[None]
    pos = torch.searchsorted(bought_key, keys).clamp(max=len(bought_key) - 1)
    hit = bought_key[pos] == keys
    hit[rows, rows] = False
    logits = logits.masked_fill(hit, -1e4)
    return F.cross_entropy(logits, rows)
