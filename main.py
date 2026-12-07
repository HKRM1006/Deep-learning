import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="HMDB51 DINOv2 entry point")
    parser.add_argument("--step", choices=["prepare", "cache", "train", "all"], default="all")
    parser.add_argument("--suite", choices=["baseline", "proposal", "all"], default="all")
    parser.add_argument("--root", type=Path, default=Path("hmdb51_work"))
    parser.add_argument("--split", type=int, default=1)
    parser.add_argument("--n-frames", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("reports/summary.csv"))
    args = parser.parse_args()

    cache_dir = args.root / "cache"
    manifest = None

    if args.step in {"prepare", "cache", "all"}:
        from src.data.preprocess import prepare_hmdb51

        manifest, _ = prepare_hmdb51(args.root, split=args.split)

    if args.step in {"cache", "all"}:
        from src.data.preprocess import build_feature_cache

        splits = ["train", "val", "test"] if args.eval_test else ["train", "val"]
        for split_name in splits:
            build_feature_cache(manifest, cache_dir, split_name, n=args.n_frames)

    if args.step in {"train", "all"}:
        from src.pipeline.baseline import BASELINE_MODELS
        from src.pipeline.pipeline import run_suite
        from src.pipeline.proposal import PROPOSAL_MODELS
        suites = {
            "baseline": BASELINE_MODELS,
            "proposal": PROPOSAL_MODELS,
            "all": {**BASELINE_MODELS, **PROPOSAL_MODELS},
        }
        models = {k: v for k, v in suites[args.suite].items() if not args.only or k in args.only}
        run_suite(
            models,
            cache_dir,
            n=args.n_frames,
            epochs=args.epochs,
            eval_test=args.eval_test,
            out_csv=args.out,
        )


if __name__ == "__main__":
    main()
