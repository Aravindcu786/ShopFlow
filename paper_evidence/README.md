# Paper Evidence Package (`./paper_evidence/`)

This directory contains all reproducible scripts, raw measurements, literature verifications, code audits, and data-collection templates generated for `ShopFlow_IEEE_Paper.tex`.

## Contents

- `consistency_audit.md` — Line-by-line Task A audit comparing paper claims vs. actual code/config (`tau`, `W_u`, thresholds, FSM, MQTT/WebSocket).
- `TBD_RESULTS.md` — Master status table for every `[TBD]` marker and headline claim (`RESOLVED`, `PENDING TEAM DATA`, `NOT FOUND`, `NEEDS LEGAL REVIEW`).
- `discrepancies.md` — Prominent summary of every mismatch between paper claims, measured CPU performance, and codebase reality.
- `references.bib` — Verified BibTeX entries (every entry opened and confirmed via Crossref/OpenAlex/arXiv/CVF/Ultralytics/AboutAmazon).
- `references_report.md` — Detailed verification report for B9(a)–(d), including corrections to existing bibliography items.
- `privacy_and_legal_summary.md` — Factual enrollment/storage/retention code trace (B6) + 1-page DPDP Act 2023 input for legal review (B7).
- `bom_and_cost.md` — Prototype hardware BOM template and cost-reduction arithmetic (B8, `NOT FOUND`).
- `replacement_text.md` — Ready-to-paste LaTeX snippets for **resolved** TBDs only.
- `data/` — Measured `latency_raw.csv`, `latency_summary.csv`, plus CSV templates `trial_log_template.csv` and `reid_eval_template.csv`.
- `scripts/` — Single-command scripts to reproduce benchmarks and score future team datasets.

---

## Reproduction Commands (Single-Command)

### 1. B1: Hardware & Environment Inspection (Run on Target Edge Mini-PC)
On Linux edge mini-PC:
```bash
lscpu && free -h && uname -a && psql --version
python3 -c "import platform, ultralytics, onnxruntime, torch, insightface; print(platform.python_version(), ultralytics.__version__, onnxruntime.__version__, torch.__version__, insightface.__version__)"
```
On Windows (already executed on local Ryzen 5 7535HS host):
```powershell
py -c "import platform, ultralytics, onnxruntime, torch, insightface; print(platform.python_version(), ultralytics.__version__, onnxruntime.__version__, torch.__version__, insightface.__version__)"
```

### 2. B2: CPU Latency Benchmark (20 warm-up + 200 measured decisions)
```powershell
py paper_evidence/scripts/benchmark_latency.py
```
Outputs `paper_evidence/data/latency_raw.csv` and `paper_evidence/data/latency_summary.csv`.

### 3. Unit Tests & Vision-Only Smoke Test
```powershell
py paper_evidence/scripts/eval_vision_only_baseline.py --smoke
Push-Location "Autonomous-Retail-Checkout-System-main (5)\Autonomous-Retail-Checkout-System-main"
py -m unittest tests.test_smart_shelf_fusion_engine -v
Pop-Location
```

---

## Team Data-Collection Protocols (Pending Items B3, B4, B5)

### Protocol for B3 & B4 (6-Scenario Trials + Vision-Only Replay)
1. Enable synchronized recording in `.env` before running live trials:
   ```ini
   ENABLE_HARDWARE_WEIGHT_SENSOR=true
   ENABLE_TRIAL_RECORDING=true
   ```
   This writes synchronized `frames/`, `frames_index.csv`, `pose_keypoints.csv`, and `weight_stream.csv` via `services/vision_only_baseline.py:TrialRecorder`.
2. Conduct **at least 30 trials per scenario** (180+ total trials) across:
   - `single_pick` (ground truth: `PICK`, qty=1)
   - `multi_item_pick` (ground truth: `PICK`, qty>=2)
   - `put_back` (ground truth: `PUT_BACK`)
   - `browse_touch_replace` (ground truth: `BROWSE_DISCARD`)
   - `leaning_impact` (no wrist in ROI; ground truth: `ACCIDENTAL_IMPACT_DISCARD`)
   - `coincidence_expiration` (weight settles >700 ms after retraction; ground truth: `UNRESOLVED_DISCARD`)
3. Log outcomes in `paper_evidence/data/trial_log_template.csv` and score with 95% Wilson confidence intervals:
   ```powershell
   py paper_evidence/scripts/score_trials.py path/to/filled_trials.csv
   ```
4. Replay the exact same recorded session directory through both `SmartShelfFusionEngine` and `VisionOnlyBaselineEngine`:
   ```powershell
   py paper_evidence/scripts/eval_vision_only_baseline.py path/to/recorded_session_dir
   ```

### Protocol for B5 (Cross-Camera Re-ID Evaluation)
1. Enroll >= 5 participants and record synchronized CAM1 (entry) + CAM2 (shelf) multi-person crossings (including solo and 2–3 simultaneous shoppers).
2. Annotate ground-truth `customer_id` per `cam2_track_id` and log candidate `(s_app, s_shape, s_time, s_route)` scores into `paper_evidence/data/reid_eval_template.csv`.
3. Compute top-1 `>=0.75` MATCHED accuracy, UNCERTAIN (`0.50-0.75`) rate, wrong-match rate, and appearance-only ablation:
   ```powershell
   py paper_evidence/scripts/score_reid.py path/to/filled_reid.csv
   ```
