from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
LOGS = ROOT / "outputs" / "reports" / "logs"
RESULTS = ROOT / "experiments" / "results"


def sh(args: list[str], log_name: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    print(f"[run] {' '.join(args)}  (log: {log_name})", flush=True)
    with open(LOGS / log_name, "a", encoding="utf-8") as f:
        r = subprocess.run([PY, *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                           env={**__import__("os").environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"})
    if r.returncode:
        raise SystemExit(f"[run] FAILED ({r.returncode}): {' '.join(args)} - see {LOGS / log_name}")


def train_and_validate(name: str, strategy: str, epochs: int | None) -> None:
    if not (RESULTS / name / "weights" / "best.pt").exists() or not (RESULTS / name / "results.csv").exists():
        cmd = ["-m", "models.train_yolo", "--experiment", name, "--strategy", strategy]
        if epochs:
            cmd += ["--epochs", str(epochs)]
        sh(cmd, f"{name}.log")
    if not (RESULTS / name / "eval" / "metrics.json").exists() or \
            "val" not in json.loads((RESULTS / name / "eval" / "metrics.json").read_text()):
        sh(["-m", "evaluation.evaluate_experiment", "--experiment", name], f"{name}_eval.log")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--skip-test", action="store_true")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    exps = [e for e in cfg["experiments"] if not args.only or e["name"] in args.only]
    for e in exps:
        train_and_validate(e["name"], e["strategy"], args.epochs)

    sh(["-m", "evaluation.compare_experiments", "--make-exp8"], "compare.log")
    train_and_validate("exp8_best_combination", "clahe_combo", args.epochs)
    sh(["-m", "evaluation.compare_experiments", "--deploy"], "compare.log")

    if not args.skip_test:
        for d in sorted(RESULTS.glob("exp*/eval/metrics.json")):
            m = json.loads(d.read_text())
            if "test" not in m:
                sh(["-m", "evaluation.evaluate_experiment", "--experiment", m["experiment"], "--test"],
                   f"{m['experiment']}_eval.log")
        sh(["-m", "evaluation.compare_experiments"], "compare.log")
    print("[run] all done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
