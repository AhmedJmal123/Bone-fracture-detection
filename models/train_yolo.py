from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.build_variant import build_variant  # noqa: E402

RESULTS = ROOT / "experiments" / "results"


def load_config() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def pick_device(requested: str | None = None) -> str:
    import torch
    if requested:
        return requested
    if torch.cuda.is_available():
        print(f"[device] CUDA: {torch.cuda.get_device_name(0)}")
        return "0"
    print("[device] No CUDA GPU detected - training on CPU (slow). Consider fewer epochs / smaller imgsz.")
    return "cpu"


def train(experiment: str, strategy: str, epochs: int | None = None, model: str | None = None,
          imgsz: int | None = None, batch: int | None = None, patience: int | None = None,
          device: str | None = None, fraction: float = 1.0, workers: int | None = None,
          exist_ok: bool = True, extra: dict | None = None) -> Path:
    from ultralytics import YOLO

    cfg = load_config()
    y = cfg["yolo"]
    data_yaml = build_variant(strategy, cfg["data"]["cache_size"])
    dev = pick_device(device)
    params = dict(
        data=str(data_yaml), epochs=epochs or y["epochs"], imgsz=imgsz or y["imgsz"],
        batch=batch or y["batch"], patience=patience if patience is not None else y["patience"],
        device=dev, workers=workers if workers is not None else y["workers"], seed=cfg["seed"],
        deterministic=False, optimizer=y["optimizer"], project=str(RESULTS), name=experiment,
        exist_ok=exist_ok, fraction=fraction, plots=True, save=True, verbose=False, cache=y.get("cache", False),
        single_cls=True, **y["augment"],
    )
    if dev == "cpu":
        params["batch"] = min(params["batch"], 8)
    if extra:
        params.update(extra)
    (RESULTS / experiment).mkdir(parents=True, exist_ok=True)
    (RESULTS / experiment / "train_params.json").write_text(json.dumps(
        {"strategy": strategy, "model": model or y["model"], **params}, indent=2, default=str))

    t0 = time.time()
    yolo = YOLO(model or y["model"])
    yolo.train(**params)
    elapsed = time.time() - t0

    run_dir = RESULTS / experiment
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        raise RuntimeError(f"Training finished but {best} is missing")
    from preprocessing.image_preprocessing import get_strategy
    meta = {"experiment": experiment, "strategy": strategy,
            "strategy_spec": get_strategy(strategy).to_dict(), "imgsz": params["imgsz"],
            "base_model": model or y["model"], "epochs_requested": params["epochs"],
            "train_seconds": round(elapsed, 1), "fraction": fraction, "device": dev,
            "smoke_test": fraction < 1.0 or params["epochs"] <= 3}
    try:
        import pandas as pd
        df = pd.read_csv(run_dir / "results.csv")
        meta["epochs_completed"] = int(len(df))
    except Exception:  # noqa: BLE001
        pass
    Path(str(best) + ".meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[train] done in {elapsed/60:.1f} min -> {best}")
    return best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--strategy", required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--model")
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--patience", type=int)
    ap.add_argument("--device")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--fraction", type=float, default=1.0, help="fraction of the training set (smoke tests)")
    args = ap.parse_args(argv)
    train(args.experiment, args.strategy, args.epochs, args.model, args.imgsz, args.batch, args.patience,
          args.device, args.fraction, args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
