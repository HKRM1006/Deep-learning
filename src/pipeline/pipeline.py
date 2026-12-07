import argparse
import copy
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from src.pipeline.baseline import BASELINE_MODELS
from src.pipeline.proposal import PROPOSAL_MODELS

SEEDS = (42, 43, 44)
DEFAULT_GRID = (
    {"lr": 3e-4, "wd": 1e-4, "dropout": 0.1},
    {"lr": 1e-4, "wd": 5e-5, "dropout": 0.05},
    {"lr": 5e-4, "wd": 3e-4, "dropout": 0.2},
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_cache(cache_path: Path, feature_kind: str = "cls_patch_mean", device: torch.device | str = "cuda"):
    data = torch.load(cache_path, map_location="cpu", weights_only=True)
    feats = torch.cat([data["cls"], data["patch_mean"]], dim=-1) if feature_kind == "cls_patch_mean" else data["cls"]
    return feats.to(device), data["labels"].to(device)


def make_loss(labels: torch.Tensor, num_classes: int, device: torch.device) -> nn.Module:
    counts = torch.bincount(labels, minlength=num_classes).float().clamp(min=1)
    weights = len(labels) / (num_classes * counts)
    return nn.CrossEntropyLoss(weight=weights.to(device))


@torch.inference_mode()
def evaluate(model: nn.Module, feats: torch.Tensor, labels: torch.Tensor, batch_size: int = 64) -> dict:
    model.eval()
    preds = []
    use_amp = feats.device.type == "cuda"
    for i in range(0, len(feats), batch_size):
        with torch.autocast(device_type=feats.device.type, enabled=use_amp):
            logits = model(feats[i : i + batch_size].float())
        preds.append(logits.argmax(dim=1).cpu())
    y_pred = torch.cat(preds).numpy()
    y_true = labels.cpu().numpy()
    return {
        "top1": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


@torch.inference_mode()
def measure_efficiency(
    model: nn.Module,
    backbone: nn.Module,
    *,
    n: int = 16,
    feature_kind: str = "cls_patch_mean",
    frame_batch_size: int = 16,
    warmup: int = 5,
    repeats: int = 20,
) -> dict:
    """Đo độ trễ (ms/clip), thông lượng (clips/s) và peak VRAM (MB) end-to-end KHÔNG dùng cache (chạy qua backbone DINOv2 + head)."""
    model.eval()
    backbone.eval()
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    pixels = torch.randn(n, 3, 224, 224, device=device)

    def sync():
        if use_amp:
            torch.cuda.synchronize(device)

    def forward_one_clip():
        cls_list, patch_list = [], []
        for chunk in pixels.split(frame_batch_size):
            tokens = backbone(pixel_values=chunk).last_hidden_state
            cls_list.append(tokens[:, 0])
            if feature_kind == "cls_patch_mean":
                patch_list.append(tokens[:, 1:].mean(dim=1))
        cls_feat = torch.cat(cls_list, dim=0)
        feats = torch.cat([cls_feat, torch.cat(patch_list, dim=0)], dim=-1) if patch_list else cls_feat
        with torch.autocast(device_type=device.type, enabled=use_amp):
            return model(feats.unsqueeze(0))

    for _ in range(warmup):
        forward_one_clip()
    sync()
    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)

    latencies = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        forward_one_clip()
        sync()
        latencies.append((time.perf_counter() - t0) * 1000.0)

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if use_amp else 0.0
    mean_ms = float(np.mean(latencies))
    return {
        "latency_p50_ms": float(np.percentile(latencies, 50)),
        "latency_p95_ms": float(np.percentile(latencies, 95)),
        "throughput_clips_s": float(1000.0 / max(mean_ms, 1e-9)),
        "peak_gpu_mb": float(peak_mb),
    }


def train_one(
    model_fn,
    train_data: tuple[torch.Tensor, torch.Tensor],
    val_data: tuple[torch.Tensor, torch.Tensor],
    *,
    seed: int,
    lr: float,
    wd: float,
    dropout: float,
    epochs: int = 8,
    batch_size: int = 2,
    num_classes: int = 51,
):
    train_x, train_y = train_data
    val_x, val_y = val_data
    device = train_x.device

    seed_everything(seed)
    model = model_fn(train_x.shape[-1], num_classes, dropout).to(device)
    criterion = make_loss(train_y, num_classes, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    gen = torch.Generator().manual_seed(seed)
    best_f1, best_metrics, best_state = -1.0, {}, None

    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(train_x), generator=gen).to(device)
        for i in range(0, len(train_x), batch_size):
            idx = order[i : i + batch_size]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(train_x[idx].float()), train_y[idx])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        metrics = evaluate(model, val_x, val_y)
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_metrics = metrics
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, {**best_metrics, "params": params}


def run_suite(
    models: dict,
    cache_dir: Path,
    *,
    n: int = 16,
    feature_kind: str = "cls_patch_mean",
    seeds: tuple[int, ...] = SEEDS,
    grid: tuple[dict, ...] = DEFAULT_GRID,
    epochs: int = 8,
    batch_size: int = 2,
    eval_test: bool = False,
    out_csv: Path | None = None,
) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = load_cache(cache_dir / f"train_n{n}.pt", feature_kind, device)
    val_data = load_cache(cache_dir / f"val_n{n}.pt", feature_kind, device)
    test_data = load_cache(cache_dir / f"test_n{n}.pt", feature_kind, device) if eval_test else None
    backbone = None
    if eval_test:
        from transformers import AutoModel

        backbone = AutoModel.from_pretrained("facebook/dinov2-base").requires_grad_(False).eval().to(device)

    rows = []
    for name, model_fn in models.items():
        best_group = None
        for hp in grid:
            group = []
            for seed in seeds:
                model, val_m = train_one(
                    model_fn, train_data, val_data,
                    seed=seed, lr=hp["lr"], wd=hp["wd"], dropout=hp["dropout"],
                    epochs=epochs, batch_size=batch_size,
                )
                group.append((model, val_m, seed, hp))
            mean_f1 = float(np.mean([g[1]["macro_f1"] for g in group]))
            if best_group is None or mean_f1 > best_group[0]:
                best_group = (mean_f1, group)

        _, chosen = best_group
        val_top1 = [g[1]["top1"] for g in chosen]
        val_f1 = [g[1]["macro_f1"] for g in chosen]
        row = {
            "model": name,
            "params": chosen[0][1]["params"],
            "best_lr": chosen[0][3]["lr"],
            "val_top1_mean": float(np.mean(val_top1)),
            "val_f1_mean": float(np.mean(val_f1)),
            "val_f1_std": float(np.std(val_f1, ddof=1)) if len(seeds) > 1 else 0.0,
        }
        if test_data is not None:
            test_res = [evaluate(g[0], *test_data) for g in chosen]
            eff = measure_efficiency(chosen[0][0], backbone, n=n, feature_kind=feature_kind)
            row["test_top1_mean"] = float(np.mean([r["top1"] for r in test_res]))
            row["test_top1_std"] = float(np.std([r["top1"] for r in test_res], ddof=1)) if len(seeds) > 1 else 0.0
            row["test_f1_mean"] = float(np.mean([r["macro_f1"] for r in test_res]))
            row["test_f1_std"] = float(np.std([r["macro_f1"] for r in test_res], ddof=1)) if len(seeds) > 1 else 0.0
            row.update(eff)

        rows.append(row)
        print(row, flush=True)

    summary = pd.DataFrame(rows)
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out_csv, index=False)
        print(f"Saved summary: {out_csv}")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["baseline", "proposal", "all"], default="all")
    parser.add_argument("--cache-dir", type=Path, default=Path("hmdb51_work/cache"))
    parser.add_argument("--out", type=Path, default=Path("reports/summary.csv"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    suites = {
        "baseline": BASELINE_MODELS,
        "proposal": PROPOSAL_MODELS,
        "all": {**BASELINE_MODELS, **PROPOSAL_MODELS},
    }
    models = {k: v for k, v in suites[args.suite].items() if not args.only or k in args.only}
    run_suite(models, args.cache_dir, epochs=args.epochs, eval_test=args.eval_test, out_csv=args.out)


if __name__ == "__main__":
    main()
