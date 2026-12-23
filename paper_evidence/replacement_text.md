# Replacement LaTeX Snippets for Resolved TBDs

Only **RESOLVED** items are filled below (using exact measured/verified facts). Items marked `PENDING TEAM DATA`, `NOT FOUND`, or `NEEDS LEGAL REVIEW` are intentionally left with their markers so no unverified claim is inserted into `ShopFlow_IEEE_Paper.tex`.

---

## 1. B9(a) — Section I (`\tbd{cite deployment reports}` and unsupported "hundreds of LiDAR units" wording)

Replace the sentence in Section I:
```latex
Economically, the sensing density needed to keep every shelf visible, reported to include dense arrays of ceiling-mounted cameras and shelf-level load-cell sensors~\cite{aboutamazon_jwo_2023,szabo2023cashierless} (or overhead depth/LiDAR sensors in privacy-oriented deployments~\cite{rukundo2025survey}), is out of reach for small retailers.
```

---

## 2. B9(b) — Section II (`\tbd{add smart-shelf references}`)

Replace the end of the third paragraph in Section II:
```latex
Combining per-shelf weight with identity-aware pose under an explicit temporal coincidence constraint remains less explored, whereas prior smart-shelf and autonomous-store systems have combined load cells with visual item recognition~\cite{ruiz2019aim3s}, multi-camera 3D pose~\cite{falcao2021isacs}, activity-assisted calibration~\cite{lin2022onshelf}, imbalanced load-cell localization~\cite{saidi2023smart}, or particle-filtered wrist tracking~\cite{jose2024smart} (see~\cite{kellermayr2022digitalization} for a review).
```

---

## 3. B9(c) — Section III-C & Bibliography (`\tbd{confirm release and citation for YOLO26 and YOLO11}`)

In Section III-C, replace `YOLO26n \cite{yolo}` with:
```latex
YOLO26n~\cite{jocher2026ultralyticsyolo26unifiedrealtime}
```
In Section IV-E, replace `YOLO11n-Pose \cite{ultralytics}` with:
```latex
YOLO11n-Pose~\cite{yolo11_ultralytics}
```
And in `\begin{thebibliography}{00}`, replace `\bibitem{ultralytics}` with the verified entries from `paper_evidence/references.bib` (`yolo11_ultralytics` and `jocher2026ultralyticsyolo26unifiedrealtime`). Also fix `\bibitem{hrnet}` pages to `5686--5696` and `\bibitem{arcface}` pages to `4685--4694`.

---

## 4. B1 — Section V-A (`\tbd{CPU, cores, RAM}`)

*(Use this text only if the evaluated edge machine is this tested Ryzen 5 7535HS host; otherwise run `lscpu`/`free -h`/`uname -a` on the actual edge mini-PC first.)*

```latex
Two consumer webcams or IP cameras and a CPU-only edge host (AMD Ryzen~5 7535HS, 6~physical / 12~logical cores, 16~GB RAM, Windows~11, Python~3.13.3) run YOLO26n and YOLO11n-Pose~\cite{jocher2026ultralyticsyolo26unifiedrealtime,yolo11_ultralytics} through PyTorch CPU (and ONNX Runtime~1.28.0 for InsightFace), PostgreSQL~18.6 with pgvector~0.5.0, and Paho MQTT (when enabled); no cloud service participates in any decision.
```

---

## 5. B2 — Section V-B & Table I (Latency cells and start/end event definition)

*(Note: Measured on the local CPU host using `yolo26n.pt` PyTorch fallback, MobileNetV3 Re-ID fallback, and PostgreSQL 18.6, without an active MQTT broker (`mqtt_active=False`). Wait for OpenVINO FP16 + MQTT PUBACK runs on the target edge mini-PC before finalizing camera/MQTT numbers if the paper retains OpenVINO FP16 + MQTT.)*

Section V-B prose replacement for `\tbd{state start and end events of the 350 ms measurement}`:
```latex
For the end-to-end decision budget, we define two complementary paths timed with \cs{perf\_counter\_ns()}: (i)~the \emph{settled-to-commit} path from entry into \cs{SETTLED\_FUSION} to database cart commit completion (mean 10.20~ms, p95 14.33~ms on CPU, excluding MQTT \cs{PUBACK} which was disabled in the local benchmark), and (ii)~the \emph{frame-to-commit} path summing per-frame detection/tracking, pose inference, fusion, and database commit (mean 126.35~ms, p95 306.27~ms, p99 547.63~ms); the 600--800~ms coincidence window and $\ge 200$~ms settling duration represent physical dwell rather than compute overhead.
```

Table I `ShopFlow` latency cells (reporting `mean / p95` ms at `n=200` after `20` warm-up):
```latex
Detection + tracking (ms) & -- & 61.57 / 104.40$^{\dagger}$ \\
Pose (ms) & -- & 54.57 / 116.99 \\
Face ID / Re-ID (ms) & -- & 191.71 / 318.30$^{\ddagger}$ (Face); 43.52 / 189.00$^{\S}$ (Re-ID) \\
Fusion + cart commit (ms) & -- & 10.20 / 14.33 \\
End-to-end decision latency & \tbd{ms} & 10.20 / 14.33 (settled); 126.35 / 306.27 (frame-to-commit) \\
```
With table footnotes noting:
`$\dagger$Measured with PyTorch yolo26n.pt fallback (OpenVINO not installed). $\ddagger$Includes per-call PostgreSQL connection setup (162.59~ms mean). $\S$MobileNetV3 fallback (gdown unavailable for OSNet).`

---

## 6. B6 — Section VI (`\tbd{confirm whether raw enrollment images are deleted and where embeddings are computed}`)

```latex
During mobile enrollment, the Android client validates face count, illumination, sharpness, and head pose locally before uploading three temporary JPEG frames (\cs{front.jpg}, \cs{left.jpg}, \cs{right.jpg}) to \cs{/api/face/enroll} and deleting its local cache copies. The backend decodes the images in memory without writing raw photographs to disk or the database, extracts three 512-D ArcFace embeddings on the edge server, and persists only those vectors in PostgreSQL (\cs{face\_embeddings}). All inference runs on the local host, so no video leaves the premises.
```
*(Note: Keep `\tbd{legal review}` in Section VI as-is until qualified legal counsel reviews `paper_evidence/privacy_and_legal_summary.md`; also keep B3, B4, B5, and B8 `[TBD]` / unverified claims flagged until team data and BOM invoices are collected.)*
