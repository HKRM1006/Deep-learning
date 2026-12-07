import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def gather_frames(frames: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    return frames.gather(1, indices.unsqueeze(-1).expand(-1, -1, frames.shape[-1]))


class UniformSelector(nn.Module):
    """Chọn đều K frame từ N frame ứng viên."""

    def __init__(self, n: int, k: int):
        super().__init__()
        idx = np.linspace(0, n - 1, k).round().astype(np.int64)
        self.register_buffer("indices", torch.from_numpy(idx), persistent=False)

    def forward(self, frames: torch.Tensor):
        idx = self.indices.unsqueeze(0).expand(frames.shape[0], -1)
        return gather_frames(frames, idx), idx, None


class RandomSelector(nn.Module):
    """Chọn ngẫu nhiên K frame (giữ thứ tự tăng dần theo thời gian)."""

    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, frames: torch.Tensor):
        order = torch.rand(frames.shape[:2], device=frames.device).argsort(dim=1)
        idx = order[:, : self.k].sort(dim=1).values
        return gather_frames(frames, idx), idx, None


class TopKSTEScorer(nn.Module):
    """Hard frame selector (P2): chấm điểm N frame rồi cắt cứng giữ K frame qua Top-K STE."""

    def __init__(
        self,
        input_dim: int,
        k: int,
        hidden_dim: int = 128,
        temperature: float = 1.0,
        gumbel: bool = False,
    ):
        super().__init__()
        self.k = k
        self.temperature = temperature
        self.gumbel = gumbel
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, frames: torch.Tensor):
        n = frames.shape[1]
        scores = self.net(frames).squeeze(-1)  # (B, N)
        ranking = scores.float()
        if self.training and self.gumbel:
            u = torch.rand_like(ranking).clamp(1e-6, 1 - 1e-6)
            ranking = ranking - (-u.log()).log()

        ranked = ranking.topk(self.k, dim=1).indices
        indices, order = ranked.sort(dim=1)
        if not self.training:
            return gather_frames(frames, indices), indices, scores

        hard = F.one_hot(ranked, n).bool()
        used = (hard.int().cumsum(dim=1) - hard.int()).bool()
        soft = (ranking.unsqueeze(1).masked_fill(used, float("-inf")) / self.temperature).softmax(dim=-1)
        order_exp = order.unsqueeze(-1).expand(-1, -1, n)
        hard, soft = hard.gather(1, order_exp), soft.gather(1, order_exp)
        weights = hard.to(frames.dtype) + (soft - soft.detach()).to(frames.dtype)
        return weights @ frames, indices, scores


class GatedAttentionScorer(nn.Module):
    """Soft frame scorer (ABMIL): chấm trọng số mềm trên toàn bộ chuỗi frame rồi gộp về 1 vector."""

    def __init__(self, input_dim: int, attn_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.v = nn.Linear(input_dim, attn_dim)
        self.u = nn.Linear(input_dim, attn_dim)
        self.drop = nn.Dropout(dropout)
        self.w = nn.Linear(attn_dim, 1)

    def forward(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.norm(frames)
        gated = self.drop(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h)))
        scores = self.w(gated).squeeze(-1)  # (B, T)
        weights = scores.float().softmax(dim=1).to(frames.dtype)
        pooled = torch.bmm(weights.unsqueeze(1), frames).squeeze(1)  # (B, D)
        return pooled, weights
