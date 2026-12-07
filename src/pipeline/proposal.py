from src.model.classifier import (
    GatedPoolHead,
    MeanPoolHead,
    TemporalDiffGatedHead,
    TemporalTransformerHead,
    VideoModel,
)
from src.model.scorer import TopKSTEScorer, UniformSelector

PROPOSAL_MODELS = {
    # Nhóm K=8 (cùng 8 frame vào head như A2_k8, P1_k8, P2_k8)
    "X1_k8": lambda d, c, drop: VideoModel(
        MeanPoolHead(d, c, use_cosine=True),
        selector=UniformSelector(16, 8),
    ),
    "X2_k8": lambda d, c, drop: VideoModel(
        TemporalTransformerHead(d, c, k=8, dropout=drop, pre_ln_residual=True),
        selector=UniformSelector(16, 8),
    ),
    "X4_k8": lambda d, c, drop: VideoModel(
        TemporalDiffGatedHead(d, c, dropout=drop, use_cosine=False),
        selector=UniformSelector(16, 8),
    ),
    "X4_topk8": lambda d, c, drop: VideoModel(
        TemporalDiffGatedHead(d, c, dropout=drop, use_cosine=False),
        selector=TopKSTEScorer(d, k=8),
    ),
    # Nhóm K=16 (dùng đủ 16 frame từ backbone, đối chứng trực tiếp với A2_k16)
    "X3_k16": lambda d, c, drop: VideoModel(GatedPoolHead(d, c, dropout=drop), selector=None),
    "X4_k16": lambda d, c, drop: VideoModel(
        TemporalDiffGatedHead(d, c, dropout=drop, use_cosine=False),
        selector=None,
    ),
    "X5_k16": lambda d, c, drop: VideoModel(
        MeanPoolHead(d, c, use_cosine=True, use_norm=True),
        selector=None,
    ),
    "X6_k16": lambda d, c, drop: VideoModel(
        TemporalDiffGatedHead(d, c, dropout=drop, use_cosine=True),
        selector=None,
    ),
}
