"""Score CAM1->CAM2 multi-person Re-ID evaluation CSV and compute appearance-only ablation (Task B5).

Expected CSV columns:
    session_id,cam2_track_id,ground_truth_cid,candidate_cid,s_app,s_shape,s_time,s_route

For each cam2_track_id, finds the candidate with highest composite score:
    S_full = 0.40 * s_app + 0.30 * s_shape + 0.15 * s_time + 0.15 * s_route
and compares against appearance-only score:
    S_app_only = s_app

Usage:
    py paper_evidence/scripts/score_reid.py paper_evidence/data/reid_eval_template.csv
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict


def evaluate_rule(rows_by_track: dict[str, list[dict]], mode: str) -> dict[str, float]:
    total = len(rows_by_track)
    matched_correct = 0
    matched_wrong = 0
    uncertain = 0
    unregistered = 0

    for _, cand_rows in rows_by_track.items():
        gt = cand_rows[0]["ground_truth_cid"].strip()
        best_cid = None
        best_score = -1.0
        for r in cand_rows:
            s_app = float(r["s_app"])
            s_shape = float(r["s_shape"])
            s_time = float(r["s_time"])
            s_route = float(r["s_route"])
            if mode == "full":
                score = 0.40 * s_app + 0.30 * s_shape + 0.15 * s_time + 0.15 * s_route
            else:
                score = s_app
            if score > best_score:
                best_score = score
                best_cid = r["candidate_cid"].strip()

        if best_cid is not None and best_score >= 0.75:
            if best_cid == gt:
                matched_correct += 1
            else:
                matched_wrong += 1
        elif best_cid is not None and best_score >= 0.50:
            uncertain += 1
        else:
            unregistered += 1

    return {
        "tracks": total,
        "top1_matched_acc_pct": 100.0 * matched_correct / total if total else 0.0,
        "wrong_match_rate_pct": 100.0 * matched_wrong / total if total else 0.0,
        "uncertain_rate_pct": 100.0 * uncertain / total if total else 0.0,
        "unregistered_rate_pct": 100.0 * unregistered / total if total else 0.0,
    }


def main() -> None:
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "paper_evidence/data/reid_eval_template.csv"
    rows_by_track: dict[str, list[dict]] = defaultdict(list)
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row.get("cam2_track_id") or str(row["cam2_track_id"]).startswith("#"):
                continue
            key = f"{row['session_id']}::{row['cam2_track_id']}"
            rows_by_track[key].append(row)

    if not rows_by_track:
        print("NO REID EVALUATION ROWS FOUND (template contains header only).")
        return

    full_res = evaluate_rule(rows_by_track, "full")
    app_res = evaluate_rule(rows_by_track, "app_only")
    print("Full composite (0.40/0.30/0.15/0.15):", full_res)
    print("Appearance-only ablation (w_a=1.0):", app_res)


if __name__ == "__main__":
    main()
