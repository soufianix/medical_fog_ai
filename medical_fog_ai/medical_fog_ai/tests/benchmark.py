"""
Performance benchmark for the deployed model(s): size, load time, RAM, CPU, latency.
Run it ON THE RASPBERRY PI to get meaningful numbers:

    python tests/benchmark.py --n 2000

Inputs are random vectors inside the training ranges: they are used ONLY for timing,
never for accuracy.
"""
from __future__ import annotations

import argparse
import json
import platform
import socket
import statistics
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import psutil
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from raspberry_pi.inference import RiskClassifier  # noqa: E402
from raspberry_pi.preprocessing import VitalsPreprocessor  # noqa: E402


def pct(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def summarize(ms):
    return {"mean_ms": statistics.fmean(ms), "median_ms": statistics.median(ms),
            "p95_ms": pct(ms, .95), "p99_ms": pct(ms, .99), "max_ms": max(ms)}


def random_rows(cfg, n, seed=0):
    rng = np.random.default_rng(seed)
    cols = []
    for f in cfg["features"]:
        lo, hi = cfg["training_ranges"][f]
        cols.append(rng.integers(0, 2, n).astype(float) if f == "Gender" else rng.uniform(lo, hi, n))
    return np.column_stack(cols)


def bench_model(path: Path, X: np.ndarray, n: int) -> dict:
    proc = psutil.Process()
    rss_before = proc.memory_info().rss
    t0 = time.perf_counter()
    model = joblib.load(path)
    load_ms = (time.perf_counter() - t0) * 1000
    rss_after = proc.memory_info().rss
    if "n_jobs" in model.get_params():
        model.set_params(n_jobs=1)

    for i in range(20):  # warm-up
        model.predict_proba(X[i:i + 1])

    lat = []
    cpu0, wall0 = time.process_time(), time.perf_counter()
    psutil.cpu_percent(interval=None)
    for i in range(n):
        row = X[i % len(X): i % len(X) + 1]
        t = time.perf_counter()
        model.predict_proba(row)
        lat.append((time.perf_counter() - t) * 1000)
    wall = time.perf_counter() - wall0
    cpu = time.process_time() - cpu0
    system_cpu = psutil.cpu_percent(interval=None)

    t = time.perf_counter()
    model.predict_proba(X[:1000])
    batch_ms = (time.perf_counter() - t) * 1000

    return {
        "file": path.name,
        "size_kb": round(path.stat().st_size / 1024, 1),
        "load_time_ms": round(load_ms, 1),
        "ram_increase_mb_after_load": round((rss_after - rss_before) / 1e6, 2),
        "single_row_predict_proba": {k: round(v, 4) for k, v in summarize(lat).items()},
        "cpu_time_per_prediction_ms": round(cpu / n * 1000, 4),
        "process_cpu_utilisation_percent_of_one_core": round(100 * cpu / wall, 1),
        "system_cpu_percent_during_loop": system_cpu,
        "batch_1000_rows_ms": round(batch_ms, 2),
    }


def bench_pipeline(model_dir: Path, n: int) -> dict:
    clf = RiskClassifier(model_dir)
    clf.warm_up()
    pre = VitalsPreprocessor(clf.config)
    msg = {"heart_rate": 78, "spo2": 97.0, "temperature": 36.9, "resp_rate": 16,
           "systolic_bp": 122, "diastolic_bp": 78, "age": 50, "gender": "Male"}
    lat = []
    for _ in range(n):
        t = time.perf_counter()
        x, _ = pre.build_vector(msg)
        clf.predict(x)
        lat.append((time.perf_counter() - t) * 1000)
    return {k: round(v, 4) for k, v in summarize(lat).items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cfg = json.loads((args.model_dir / "config.json").read_text())
    X = random_rows(cfg, max(args.n, 1000))
    device = "unknown"
    model_file = Path("/proc/device-tree/model")
    if model_file.exists():
        device = model_file.read_bytes().decode(errors="ignore").strip("\x00")

    result = {
        "host": socket.gethostname(), "device": device, "machine": platform.machine(),
        "python": platform.python_version(), "scikit_learn": sklearn.__version__,
        "cpu_count": psutil.cpu_count(), "n_predictions": args.n,
        "models": {
            "random_forest": bench_model(args.model_dir / cfg["model_file"], X, args.n),
            "decision_tree_baseline": bench_model(args.model_dir / cfg["baseline_file"], X, args.n),
        },
        "full_pipeline_validate_plus_predict": bench_pipeline(args.model_dir, args.n),
    }
    out = args.out or (ROOT / "reports" / f"benchmark_{socket.gethostname()}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
