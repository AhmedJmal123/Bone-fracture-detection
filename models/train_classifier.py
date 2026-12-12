from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from dataset.build_variant import VARIANT_ROOT, build_variant  # noqa: E402
from evaluation.classification_metrics import best_threshold, binary_metrics, roc_points  # noqa: E402
from preprocessing.image_preprocessing import letterbox  # noqa: E402
from visualization import charts  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class XrayDataset(Dataset):
    def __init__(self, root: Path, split: str, size: int, train: bool):
        self.paths = sorted((root / "images" / split).glob("*.jpg"))
        self.labels = [int(bool((root / "labels" / split / f"{p.stem}.txt").read_text().strip()))
                       for p in self.paths]
        self.size, self.train = size, train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = cv2.imread(str(self.paths[i]), cv2.IMREAD_COLOR)
        if self.train:
            if np.random.rand() < 0.5:
                img = cv2.flip(img, 1)
            h, w = img.shape[:2]
            ang = np.random.uniform(-10, 10)
            sc = np.random.uniform(0.9, 1.1)
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
            M[:, 2] += np.random.uniform(-0.05, 0.05, 2) * (w, h)
            img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            alpha, beta = np.random.uniform(0.8, 1.2), np.random.uniform(-20, 20)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        img, _, _ = letterbox(img, self.size, color=0)
        x = (img[..., ::-1].astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.tensor(self.labels[i], dtype=torch.float32)


def build_model(arch: str) -> nn.Module:
    import torchvision.models as tvm
    if arch == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    elif arch == "resnet50":
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, 1)
    else:
        raise ValueError(arch)
    return m


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ss = [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(x.to(device, non_blocking=True)).squeeze(1)
        ss.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ss)


def run(args) -> int:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())["classifier"]
    arch = args.arch or cfg["arch"]
    size, epochs = args.imgsz or cfg["imgsz"], args.epochs or cfg["epochs"]
    root = build_variant(args.strategy).parent
    out = ROOT / "experiments" / "results" / f"classifier_{arch}_{args.strategy}"
    out.mkdir(parents=True, exist_ok=True)
    weights = ROOT / "models" / "weights" / f"classifier_{arch}_{args.strategy}.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nw = 0 if args.workers is None and device.type == "cpu" else (args.workers if args.workers is not None else 4)
    mk = lambda split, train: DataLoader(XrayDataset(root, split, size, train), batch_size=cfg["batch"],  # noqa: E731
                                         shuffle=train, num_workers=nw, pin_memory=device.type == "cuda",
                                         persistent_workers=nw > 0)
    metrics_path = out / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    model = build_model(arch).to(device)

    if not args.test:
        train_dl, val_dl = mk("train", True), mk("val", False)
        labels = np.array(train_dl.dataset.labels)
        pos_w = torch.tensor((labels == 0).sum() / max(1, labels.sum()), device=device)
        crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=epochs * len(train_dl),
                                                    pct_start=0.15)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        history, best_auc, bad = [], -1.0, 0
        t0 = time.time()
        for ep in range(1, epochs + 1):
            model.train()
            tot, n = 0.0, 0
            for x, y in train_dl:
                x, y = x.to(device, non_blocking=True), y.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    loss = crit(model(x).squeeze(1), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot += loss.item() * len(y)
                n += len(y)
            yv, sv = predict(model, val_dl, device)
            vloss = float(nn.functional.binary_cross_entropy_with_logits(
                torch.logit(torch.tensor(sv).clamp(1e-6, 1 - 1e-6)), torch.tensor(yv), pos_weight=pos_w.cpu()))
            auc = binary_metrics(yv, sv, 0.5)["roc_auc"]
            history.append({"epoch": ep, "train_loss": tot / n, "val_loss": vloss, "val_auc": auc})
            print(f"[clf] epoch {ep}/{epochs} train_loss={tot/n:.4f} val_loss={vloss:.4f} val_auc={auc:.4f}",
                  flush=True)
            if auc > best_auc:
                best_auc, bad = auc, 0
                weights.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"arch": arch, "imgsz": size, "strategy": args.strategy,
                            "state_dict": model.state_dict()}, weights)
            else:
                bad += 1
                if bad >= args.patience:
                    print("[clf] early stopping")
                    break
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        metrics.update({"arch": arch, "strategy": args.strategy, "imgsz": size, "epochs_completed": len(history),
                        "best_val_auc": best_auc, "train_seconds": round(time.time() - t0, 1)})
        _plot_history(history, out / "training_curves.png")

    ckpt = torch.load(weights, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    split = "test" if args.test else "val"
    y, s = predict(model, mk(split, False), device)
    pd.DataFrame({"image_id": [p.stem for p in mk(split, False).dataset.paths], "label": y, "score": s}) \
        .to_csv(out / f"{split}_scores.csv", index=False)
    if split == "val":
        thr, _ = best_threshold(y, s, "f1")
        metrics["image_threshold"] = thr
    elif "image_threshold" not in metrics:
        raise RuntimeError("Validation threshold missing - train / validate first")
    m = binary_metrics(y, s, metrics["image_threshold"])
    metrics[split] = {"classification": m}
    charts.confusion_matrix_plot(m["tp"], m["fp"], m["tn"], m["fn"], f"{arch} — {split}", out / f"cm_{split}.png")
    fpr, tpr, _ = roc_points(y, s)
    charts.roc_plot([(arch, fpr, tpr, m["roc_auc"])], f"ROC — {split}", out / f"roc_{split}.png")
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({split: {k: m[k] for k in ("accuracy", "precision", "recall", "specificity", "f1",
                                               "roc_auc", "threshold")}}, indent=2))
    return 0


def _plot_history(history, path):
    import matplotlib.pyplot as plt
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    axes[0].plot(df.epoch, df.train_loss, color=charts.SERIES[0], label="train")
    axes[0].plot(df.epoch, df.val_loss, color=charts.SERIES[1], label="validation")
    axes[0].set_title("BCE loss")
    axes[0].legend()
    axes[1].plot(df.epoch, df.val_auc, color=charts.SERIES[0])
    axes[1].set_title("Validation ROC-AUC")
    for a in axes:
        a.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["efficientnet_b0", "resnet50"])
    ap.add_argument("--strategy", default="original")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--test", action="store_true")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
