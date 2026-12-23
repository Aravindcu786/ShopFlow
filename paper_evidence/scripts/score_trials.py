"""Score recorded SmartShelfFusionEngine trials from CSV and compute 95% Wilson CIs (Task B3).

Usage:
    py paper_evidence/scripts/score_trials.py paper_evidence/data/trial_log_template.csv
"""

from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict

COMMIT_SCENARIOS = {"single_pick", "multi_item_pick", "put_back"}
DISCARD_SCENARIOS = {"browse_touch_replace", "leaning_impact", "coincidence_expiration"}
EXPECTED_OUTCOME_BY_SCENARIO = {
    "single_pick": "PICK",
    "multi_item_pick": "PICK",
    "put_back": "PUT_BACK",
    "browse_touch_replace": "BROWSE_DISCARD",
    "leaning_impact": "ACCIDENTAL_IMPACT_DISCARD",
    "coincidence_expiration": "UNRESOLVED_DISCARD",
}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def score_csv(csv_path: str) -> None:
    by_scenario: dict[str, list[dict]] = defaultdict(list)
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row.get("trial_id") or str(row["trial_id"]).startswith("#"):
                continue
            by_scenario[row["scenario"].strip()].append(row)

    if not by_scenario:
        print("NO TRIAL ROWS FOUND (template contains header/example only).")
        return

    commit_k = commit_n = 0
    discard_k = discard_n = 0

    print("scenario | trials | correct | accuracy_pct | 95pct_wilson_ci")
    print("--- | ---: | ---: | ---: | ---")
    for scen, rows in sorted(by_scenario.items()):
        n = len(rows)
        k = sum(
            1
            for r in rows
            if r["system_outcome"].strip() == r["ground_truth"].strip()
        )
        lo, hi = wilson_ci(k, n)
        print(f"{scen} | {n} | {k} | {100.0 * k / n:.2f}% | [{100.0 * lo:.2f}%, {100.0 * hi:.2f}%]")
        if scen in COMMIT_SCENARIOS:
            commit_k += k
            commit_n += n
        elif scen in DISCARD_SCENARIOS:
            discard_k += k
            discard_n += n

    if commit_n > 0:
        lo, hi = wilson_ci(commit_k, commit_n)
        print(
            f"\nCommit accuracy (single_pick + multi_item_pick + put_back): "
            f"{commit_k}/{commit_n} = {100.0 * commit_k / commit_n:.2f}% "
            f"(95% Wilson CI [{100.0 * lo:.2f}%, {100.0 * hi:.2f}%])"
        )
    if discard_n > 0:
        lo, hi = wilson_ci(discard_k, discard_n)
        print(
            f"False-positive rejection (browse + leaning_impact + coincidence_expiration): "
            f"{discard_k}/{discard_n} = {100.0 * discard_k / discard_n:.2f}% "
            f"(95% Wilson CI [{100.0 * lo:.2f}%, {100.0 * hi:.2f}%])"
        )


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "paper_evidence/data/trial_log_template.csv"
    score_csv(path)
