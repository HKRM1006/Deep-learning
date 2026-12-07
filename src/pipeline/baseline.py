from src.model.classifier import MeanPoolHead, TemporalTransformerHead, VideoModel
from src.model.scorer import TopKSTEScorer, UniformSelector

BASELINE_MODELS = {
    "A2_k8": lambda d, c, drop: VideoModel(MeanPoolHead(d, c), selector=UniformSelector(16, 8)),
    "A2_k16": lambda d, c, drop: VideoModel(MeanPoolHead(d, c), selector=None),
    "P1_k8": lambda d, c, drop: VideoModel(
        TemporalTransformerHead(d, c, k=8, dropout=drop, pre_ln_residual=False),
        selector=UniformSelector(16, 8),
    ),
    "P2_k8": lambda d, c, drop: VideoModel(
        TemporalTransformerHead(d, c, k=8, dropout=drop, pre_ln_residual=False),
        selector=TopKSTEScorer(d, k=8),
    ),
}
