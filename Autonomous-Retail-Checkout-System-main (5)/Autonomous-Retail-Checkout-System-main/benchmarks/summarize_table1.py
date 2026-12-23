"""Summarize ShopFlow Table I latency metrics (mean, std, p95 in ms).

Reads ``benchmarks/latency_log.csv`` (or a specified CSV path) produced by
``benchmark_logger.py`` during live operation or ``python benchmark_logger.py``.

Usage:
    python benchmarks/summarize_table1.py
    python benchmarks/summarize_table1.py --input benchmarks/latency_log.csv
"""

from __future__ import annotations

import argparse
import os
import sys

_BACKEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _BACKEND_ROOT not in sys.path:
    sys.path.insert(0, _BACKEND_ROOT)

from benchmark_logger import DEFAULT_LOG_PATH, STAGE_COLUMNS, summarize_csv


DISPLAY_LABELS = {
    "detection_tracking_ms": "Detection + Tracking (YOLO26n + ByteTrack)",
    "pose_ms": "Pose Estimation (YOLO11n-Pose)",
    "face_id_ms": "Face ID (InsightFace + pgvector)",
    "reid_ms": "Person Re-ID (OSNet + Silhouette + Route)",
    "fusion_commit_ms": "Fusion + Cart Commit + Broadcast",
    "e2e_decision_ms": "End-to-End Decision Latency",
}


def format_table1(summary: dict[str, dict[str, float]]) -> str:
    """Format Table I metrics as a clean CLI table."""
    header = f"{'Stage':46s} | {'n':>5s} | {'Mean (ms)':>10s} | {'Std (ms)':>9s} | {'p95 (ms)':>9s}"
    sep = "-" * len(header)
    lines = [sep, header, sep]
    for stage in STAGE_COLUMNS:
        st = summary.get(stage, {})
        count = int(st.get("count", 0))
        label = DISPLAY_LABELS.get(stage, stage)
        if count == 0:
            lines.append(f"{label:46s} | {0:5d} | {'N/A':>10s} | {'N/A':>9s} | {'N/A':>9s}")
        else:
            lines.append(
                f"{label:46s} | {count:5d} | "
                f"{st['mean_ms']:10.2f} | {st['std_ms']:9.2f} | {st['p95_ms']:9.2f}"
            )
    lines.append(sep)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute Table I mean, std, and p95 latencies (ms) from latency_log.csv."
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_LOG_PATH,
        help=f"Path to latency CSV (default: {DEFAULT_LOG_PATH})",
    )
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Latency log not found: {os.path.abspath(args.input)}")
        print("Run ShopFlow or `python benchmark_logger.py --iters 30` first to collect samples.")
        sys.exit(1)

    summary = summarize_csv(args.input)
    print(f"\nShopFlow Table I Latency Summary ({os.path.abspath(args.input)})")
    print(format_table1(summary))


if __name__ == "__main__":
    main()
