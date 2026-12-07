import torch
from torch import nn
from torch.nn import functional as F

from src.model.scorer import GatedAttentionScorer


class CosineLinear(nn.Module):
    """Lớp phân loại chuẩn hóa L2 (Baseline++, Chen et al. 2019)."""

    def __init__(self, input_dim: int, num_classes: int, init_scale: float = 16.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, input_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x.float(), dim=-1)
        w_norm = F.normalize(self.weight.float(), dim=-1)
        return (self.scale.float() * F.linear(x_norm, w_norm)).to(x.dtype)


class MeanPoolHead(nn.Module):
    """Mean pooling + Linear / Cosine (dùng cho A2, X1, X5)."""

    def __init__(self, input_dim: int, num_classes: int, use_cosine: bool = False, use_norm: bool = False):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim) if use_norm else nn.Identity()
        self.fc = CosineLinear(input_dim, num_classes) if use_cosine else nn.Linear(input_dim, num_classes)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.fc(self.norm(frames.mean(dim=1)))


class TemporalTransformerHead(nn.Module):
    """Temporal Transformer (P1 nếu pre_ln_residual=False, X2 nếu pre_ln_residual=True)."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        k: int,
        depth: int = 2,
        dim: int = 192,
        heads: int = 4,
        mlp_ratio: int = 2,
        dropout: float = 0.1,
        pre_ln_residual: bool = False,
    ):
        super().__init__()
        self.pre_ln_residual = pre_ln_residual
        self.in_norm = nn.LayerNorm(input_dim) if pre_ln_residual else nn.Identity()
        self.proj = nn.Linear(input_dim, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, k + 1, dim))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)

        layer = nn.TransformerEncoderLayer(
            dim, heads, dim * mlp_ratio, dropout=dropout, activation="gelu",
            batch_first=True, norm_first=pre_ln_residual,
        )
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(dim) if pre_ln_residual else nn.Identity()
        self.fc = nn.Linear(dim, num_classes)

        if pre_ln_residual:
            self.base_fc = nn.Linear(input_dim, num_classes)
            self.res_alpha = nn.Parameter(torch.zeros(()))

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        seq = torch.cat((self.cls.expand(frames.shape[0], -1, -1), self.proj(self.in_norm(frames))), dim=1)
        temp_logits = self.fc(self.out_norm(self.encoder(seq + self.pos)[:, 0]))
        if self.pre_ln_residual:
            return self.base_fc(frames.mean(dim=1)) + self.res_alpha * temp_logits
        return temp_logits


class GatedPoolHead(nn.Module):
    """X3: Residual Gated Attention Pooling."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        attn_dim: int = 128,
        dropout: float = 0.1,
        use_cosine: bool = False,
    ):
        super().__init__()
        self.scorer = GatedAttentionScorer(input_dim, attn_dim, dropout)
        self.res_alpha = nn.Parameter(torch.zeros(()))
        self.norm = nn.LayerNorm(input_dim)
        self.drop = nn.Dropout(dropout)
        self.fc = CosineLinear(input_dim, num_classes) if use_cosine else nn.Linear(input_dim, num_classes)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        mean_feat = frames.mean(dim=1)
        attn_feat, _ = self.scorer(frames)
        fused = mean_feat + self.res_alpha * (attn_feat - mean_feat)
        return self.fc(self.drop(self.norm(fused)))


class TemporalDiffGatedHead(nn.Module):
    """X4 (use_cosine=False) & X6 (use_cosine=True): Luồng tĩnh + Sai phân thời gian (f_{t+1} - f_t)."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        attn_dim: int = 128,
        diff_dim: int = 96,
        dropout: float = 0.1,
        use_cosine: bool = False,
    ):
        super().__init__()
        self.static_scorer = GatedAttentionScorer(input_dim, attn_dim, dropout)
        self.static_alpha = nn.Parameter(torch.zeros(()))

        self.diff_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, diff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.diff_scorer = GatedAttentionScorer(diff_dim, attn_dim, dropout)
        self.diff_out = nn.Linear(diff_dim, input_dim)
        self.diff_alpha = nn.Parameter(torch.zeros(()))

        self.norm = nn.LayerNorm(input_dim)
        self.drop = nn.Dropout(dropout)
        self.fc = CosineLinear(input_dim, num_classes) if use_cosine else nn.Linear(input_dim, num_classes)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        mean_feat = frames.mean(dim=1)
        attn_feat, _ = self.static_scorer(frames)
        static_feat = mean_feat + self.static_alpha * (attn_feat - mean_feat)

        diffs = frames[:, 1:] - frames[:, :-1]  # (B, T-1, D)
        diff_pooled, _ = self.diff_scorer(self.diff_proj(diffs))
        motion_feat = self.diff_out(diff_pooled)

        fused = static_feat + self.diff_alpha * motion_feat
        return self.fc(self.drop(self.norm(fused)))


class VideoModel(nn.Module):
    """Ghép tùy ý một selector/scorer (tùy chọn) với một classifier."""

    def __init__(self, classifier: nn.Module, selector: nn.Module | None = None):
        super().__init__()
        self.selector = selector
        self.classifier = classifier

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if self.selector is not None:
            frames, _, _ = self.selector(frames)
        return self.classifier(frames)
