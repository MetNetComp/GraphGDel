import argparse
import csv
from pathlib import Path

import torch

from . import DATASETS, load_core, load_dataset, load_directory, predict, train


def summary(data):
    print(
        f"{data.name or 'custom'}: {len(data.genes)} genes, {len(data.nodes)} nodes, {len(data.edges)} edges, {len(data.labels)} labeled targets"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="graphgdel", description="Predict candidate gene deletion strategies"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("datasets", help="List bundled networks")
    check = sub.add_parser("validate", help="Check custom input tables")
    check.add_argument("--data", required=True, type=Path)
    fit = sub.add_parser("train", help="Train on custom tables")
    inputs = fit.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--data", type=Path)
    inputs.add_argument(
        "--core", action="store_true", help="Use the reviewed core network"
    )
    fit.add_argument(
        "--sampling", choices=["fixed", "rotate", "protect"], default="rotate"
    )
    fit.add_argument(
        "--validation-target",
        action="append",
        help="Reserve a labeled target for validation (repeatable)",
    )
    fit.add_argument(
        "--variant",
        choices=["paper", "product"],
        default="paper",
        help="Paper model or product head with training logit correction",
    )
    fit.add_argument(
        "--selection",
        choices=["bce", "auc"],
        default="bce",
        help="Validation metric for selecting an epoch",
    )
    fit.add_argument("--epochs", type=int, default=100)
    fit.add_argument("--seed", type=int, default=1001)
    run = sub.add_parser("predict", help="Write gene retention scores")
    group = run.add_mutually_exclusive_group(required=True)
    group.add_argument("--dataset", choices=DATASETS)
    group.add_argument("--data", type=Path)
    group.add_argument(
        "--core",
        action="store_true",
        help="Use the reviewed core network",
    )
    run.add_argument("--checkpoint", type=Path, help="Custom model file")
    run.add_argument(
        "--threshold", type=float, help="Override the checkpoint threshold"
    )
    run.add_argument("--target", help="Target ID (default: all)")
    for cmd in (run, fit):
        cmd.add_argument(
            "--output", type=Path, required=True, help="New output directory"
        )
        cmd.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        if args.command == "datasets":
            for k in DATASETS:
                summary(load_dataset(k))
            return
        data = (
            load_directory(args.data)
            if args.data
            else load_core()
            if args.core
            else load_dataset(args.dataset)
        )
        if args.command == "validate":
            summary(data)
            return
        if args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable")
        if args.command == "predict" and args.data and not args.checkpoint:
            raise ValueError("Provide --checkpoint when predicting with --data")
        if args.output.exists():
            raise ValueError("Choose a new output directory")
        if args.command == "train":
            path = args.output / "model.pt"
            losses = train(
                data,
                path,
                epochs=args.epochs,
                seed=args.seed,
                device=args.device,
                sampling=args.sampling,
                validation=args.validation_target,
                variant=args.variant,
                selection=args.selection,
            )
            info = torch.load(path, weights_only=True, map_location="cpu")
            print(
                f"{path} (selected epoch {info['epoch']}, threshold {info['threshold']:.2f}, final loss {losses[-1]:.5f})"
            )
        else:
            rows = predict(
                data,
                args.target,
                checkpoint=args.checkpoint,
                threshold=args.threshold,
                device=args.device,
            )
            args.output.mkdir(parents=True)
            path = args.output / "predictions.csv"
            with path.open("x", newline="", encoding="utf8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(f"{len(rows)} predictions in {path}")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
