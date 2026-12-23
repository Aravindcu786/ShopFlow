# Discrepancies Between Paper Claims, Measured Results, and Codebase

This document flags every case where `ShopFlow_IEEE_Paper.tex` claims disagree with workspace measurements, available data, or the actual source code.

## 1. Headline Quantitative Claims (Rule 3 Check)

| Claim in Paper | Verification / Measured Result | Discrepancy Flag |
|---|---|---|
| **98.4% pick/put-back accuracy** (Abstract, Sec. I, Sec. V-A, Table I, Sec. VII) | **UNVERIFIED / NO TRIAL DATA.** Only 8 synthetic unit tests (`test_smart_shelf_fusion_engine.py`) and 114 unit-test DB rows (`test_retail_system.py`) exist. No physical trial recordings or ground-truth trial logs exist in workspace or PostgreSQL. | **CRITICAL — UNVERIFIED CLAIM** |
| **99.1% false-positive rejection** (Abstract, Sec. I, Sec. V-A, Table I, Sec. VII) | **UNVERIFIED / NO TRIAL DATA.** Same as above; no physical trials of browse-and-replace, leans/impacts, or window expiration exist. | **CRITICAL — UNVERIFIED CLAIM** |
| **< 350 ms end-to-end decision latency** (Abstract, Sec. I, Table I, Sec. VII) | **CONDITIONALLY MET ON COMPUTE PATH, INCOMPLETE ON MQTT.** Measured on local CPU (`AMD Ryzen 5 7535HS`, `n=200` after 20 warm-up):<br>- Settled-weight-to-DB-commit (`SETTLED_FUSION -> CartService`): **mean 10.205 ms, p95 14.332 ms, p99 17.529 ms** (`< 350 ms`, *excluding* MQTT PUBACK because `paho-mqtt` is not installed).<br>- Shelf-frame-to-commit (`det_track + pose + fusion + cart_commit`): **mean 126.349 ms, p95 306.266 ms** (`< 350 ms`), **p99 547.625 ms** (`> 350 ms`).<br>- Wrist-retraction-to-commit additionally includes physical load-cell settling (`>= 200 ms` in `FusionConfig`, bounded by `700 ms` coincidence window).<br>- Also note: `yolo26n` ran in PyTorch (`yolo26n.pt`), NOT OpenVINO FP16; Re-ID ran MobileNetV3 fallback (`gdown` missing). | **PARTIAL / CONDITIONAL** (depends on definition, excludes MQTT PUBACK, not yet measured on target edge PC with OpenVINO + MQTT) |
| **> 85% hardware cost reduction / < 0.15 relative cost** (Abstract, Sec. I, Table I, Sec. VII) | **NOT FOUND.** No BOM invoices/prices and no reference overhead-grid cost source exist in the workspace. | **CRITICAL — UNVERIFIED CLAIM** |
| **35–50 FPS on CPU for YOLO26n** (Sec. III-C) | **MISMATCH IN CURRENT ENV.** `yolo26n_openvino_model` and `openvino` are absent. Measured `yolo26n.pt` + ByteTrack (`imgsz=256`) on local CPU: **mean 61.573 ms (16.2 FPS)**, **p50 49.983 ms (20.0 FPS)**, **p95 104.403 ms (9.6 FPS)** for a single camera. | **MISMATCH (16–20 FPS PyTorch CPU vs 35–50 FPS claimed)** |

## 2. Code-vs-Paper & Environment Discrepancies

1. **WebSocket Claim vs. Implementation:** Abstract & Sec. IV-D state cart updates use *"both MQTT and WebSockets"*. There is **zero WebSocket/Socket.IO code** anywhere in the backend, dashboard, or Android app (both use HTTP REST polling; `paho-mqtt` is also not installed in this environment and `ENABLE_MQTT=false` by default).
2. **Face Recognition Thresholds & Max Frames:** Sec. III-C claims `>= 0.40` ACCEPTED, `0.18–0.40` COLLECTING, `< 0.18` UNREGISTERED, max `8` frames. `config.py:26-28` actually uses `0.45`, `0.35`, and `5` attempts.
3. **Enrollment Quality & Pose Gates:** Sec. III-B claims `<= 30°` yaw/pitch/roll, Laplacian variance `> 80.0`, grayscale `40–220`. Android `FaceFrameAnalyzer.java` uses `35–230`, `>= 30.0`, `roll <= 20°`, `pitch <= 22°`, `yaw` by pose; backend `face_service.py` enrollment uses `30–235`, `>= 25.0`, `roll <= 35°`, `yaw <= 22°` (front) / `>= 8°` (side), no pitch gate; CAM1 live gate uses `30–235`, `>= 5.0`, `40°/35°/35°`.
4. **Privacy & Encryption Claims:**
   - Sec. VI asks whether raw images are deleted and where embeddings are computed: Android actually uploads **raw JPEGs** over HTTP (manifest sets `usesCleartextTraffic="true"`), backend computes embeddings in RAM and does not save raw images, and Android deletes its temp cache files.
   - Android UI (`"256-bit Encrypted Biometric ID"`) and `SettingsActivity` Privacy Policy claim biometric encryption, yet `face_embeddings` stores unencrypted `Vector(512)` in PostgreSQL.
   - No customer/embedding deletion endpoint or `PersonReIDEngine.gallery` session-close pruning exists.
5. **Settling Criteria & Residual / Hover Logic:**
   - Sec. IV-C & Alg. 1 state `sigma_10 <= 2.0 g` for `>= 150 ms`; `FusionConfig` defaults are `2.5 g` for `>= 200 ms` (`0.20 s`).
   - Alg. 1 rejects PICK if residual `> N * tau`; `smart_shelf_fusion_engine.py:595-600` only halves confidence and **still commits**.
   - Alg. 1 emits `DISCARD (HOVER)` immediately in `INSIDE_ROI`; code transitions to `RETRACTING -> SETTLED_FUSION` and emits `BROWSE_DISCARD` (`HOVER_DISCARD` is never returned).
6. **Runtime Versions & Backbones:**
   - Paper states `PostgreSQL 16`; local environment runs `PostgreSQL 18.6`.
   - Paper states `YOLO11n-Pose` runs through OpenVINO and ONNX Runtime; code runs `yolo11n-pose.pt` via PyTorch (`POSE_MODEL_WEIGHTS`).
   - Current environment lacks `gdown`, so `PersonReIDEngine` logs a `ModuleNotFoundError` for `osnet_x0_25` and silently falls back to `mobilenet_v3_small`.
7. **Literature / Citation Errors:**
   - Sec. I claims *"hundreds of ceiling-mounted LiDAR units"*, which is **not supported** by official Amazon Go / Just Walk Out sources (`aboutamazon.com` reports ceiling-mounted cameras and shelf load-cell sensors).
   - Sec. III-C cites `\cite{yolo}` (Redmon 2016 YOLOv1) for `YOLO26n` instead of `arXiv:2606.03748`.
   - Sec. III-B cites `\cite{epnp}` for `cv2.solvePnP`, which uses `cv2.SOLVEPNP_ITERATIVE` (not EPnP).
   - Sec. IV-A cites `\cite{faiss}` for PostgreSQL `pgvector`.
   - `\bibitem{hrnet}` page range should be `5686--5696` (not `5693--5703`) and `\bibitem{arcface}` should be `4685--4694` (not `4690--4699`) per IEEE Xplore DOIs.
