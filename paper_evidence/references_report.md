# Task B9: Literature Verification Report

Every reference below was opened and verified directly against Crossref, OpenAlex, arXiv API, CVF Open Access, Ultralytics Docs, or About Amazon on 2026-12-15.

---

## B9(a): Deployment Reports (`\tbd{cite deployment reports}`)

**Critical finding regarding paper claim:** Section I of `ShopFlow_IEEE_Paper.tex` states: *"reported to include hundreds of ceiling-mounted LiDAR units and high-end camera clusters \tbd{cite deployment reports}"*. **None** of the opened primary or peer-reviewed sources support *"hundreds of ceiling-mounted LiDAR units"* for Amazon Go / Just Walk Out. Official Amazon reporting states that stores use overhead ceiling-mounted cameras plus shelf load-cell sensors, while academic surveys review LiDAR separately as an alternative depth/privacy modality. **Recommended wording fix:** replace *"hundreds of ceiling-mounted LiDAR units and high-end camera clusters"* with *"dense arrays of ceiling-mounted cameras and shelf-level load-cell sensors (or overhead depth/LiDAR sensors in privacy-oriented deployments)"*.

1. **Amazon Staff (2023)** — *"How generative AI helps Amazon eliminate checkout lines and revolutionize the shopping experience"*, About Amazon, Sep. 2023. URL: `https://www.aboutamazon.com/news/retail/how-does-amazon-just-walk-out-work`
   - **Verified quote from opened page:** *"Once inside the store, you will find several specialized cameras mounted to the ceiling with a view of the entire store area."* and *"A fusion of input from the weight sensor, known as a 'load-cell sensor,' on the shelves and the cameras helps the system figure out what item was picked up by the shopper."*
   - **Supports claim:** Commercial cashierless stores rely on ceiling-mounted camera networks fused with shelf load-cell sensors.
2. **Szabó-Szentgróti, Rámháp, and Kézai (2023)** — *"Systematic Review of Cashierless Stores (Just Walk Out Stores) Revolutionizing The Retail"*, *Management & Marketing*, vol. 18, no. s1, pp. 427–448, DOI: `10.2478/mmcks-2023-0023`.
   - **Supports claim:** Commercial Just Walk Out stores deploy multi-sensor camera and self-organising shelf infrastructure, motivating lower-cost alternatives for small retailers.
3. **Rukundo et al. (2025)** — *"A Survey of Challenges and Sensing Technologies in Autonomous Retail Systems"*, `arXiv:2503.07997`, URL: `https://arxiv.org/abs/2503.07997`.
   - **Supports claim:** Surveys camera grids, LiDAR depth tracking, RFID, vibration, and weight sensing in autonomous stores and documents their cost/scalability tradeoffs.

---

## B9(b): Smart-Shelf & Camera+Weight Fusion References (`\tbd{add smart-shelf references}`)

Six peer-reviewed papers (2019–2024) opened and verified via Crossref and OpenAlex:

1. **Ruiz et al. (2019)** — *"AIM3S: Autonomous Inventory Monitoring through Multi-Modal Sensing for Cashier-Less Convenience Stores"*, *Proc. ACM BuildSys '19*, pp. 135–144, DOI: `10.1145/3360322.3360834`.
   - **Supports claim:** Foundational academic system fusing shelf weight changes with visual recognition to track pickups and returns (up to 93.2% item ID accuracy across 85 items / 33 SKUs).
2. **Falcão et al. (2021)** — *"ISACS: In-Store Autonomous Checkout System for Retail"*, *Proc. ACM IMWUT*, vol. 5, no. 3, pp. 1–26, DOI: `10.1145/3478086`.
   - **Supports claim:** Demonstrates scalable store-level checkout fusing 3D human pose estimation with shelf weight sensors (96.4% daily receipt accuracy over 13 months), while using a multi-camera 3D setup rather than ShopFlow's decoupled 2-camera + explicit 8-state coincidence FSM.
3. **Lin et al. (2022)** — *"On-Shelf Load Cell Calibration for Positioning and Weighing Assisted by Activity Detection: Smart Store Scenario"*, *IEEE Sensors Journal*, vol. 22, no. 4, pp. 3455–3463, DOI: `10.1109/JSEN.2022.3140356`.
   - **Supports claim:** Addresses load-cell calibration imbalance and item localization on smart shelves using camera activity detection and ML models.
4. **Kellermayr-Scheucher, Hörandner, and Brandtner (2022)** — *"Digitalization at the Point-of-Sale in Grocery Retail -- State of the Art of Smart Shelf Technology and Application Scenarios"*, *Procedia Computer Science*, vol. 196, pp. 77–84, DOI: `10.1016/j.procs.2021.11.075`.
   - **Supports claim:** Surveys smart-shelf weight and vision architectures and their retail deployment constraints.
5. **Saidi and El Bakkali (2023)** — *"Smart position detection of shelf-load based on imbalanced load cell sensors"*, *Proc. IEEE ADACIS*, pp. 1–5, DOI: `10.1109/ADACIS59737.2023.10424158`.
   - **Supports claim:** Evaluates imbalanced shelf load-cell arrays for item localization and load tracking.
6. **Jose et al. (2024)** — *"Smart Shelf System for Customer Behavior Tracking in Supermarkets"*, *Sensors*, vol. 24, no. 2, art. 367, DOI: `10.3390/s24020367`.
   - **Supports claim:** Directly comparable camera+load-cell fusion baseline (`PACK-RMPF`) combining 12 load-cell pairs, wrist keypoints (R-CNN + StrongSORT), NTP timestamp sync, particle filtering, and RANSAC (76.33% overall recall).
7. *(Bonus verified IEEE conference hardware ref)* **Somai, Molnár, and Domokos (2019)** — *"Intelligent IoT Shelf Design and Development"*, *Proc. IEEE CINTI-MACRo*, pp. 61–64, DOI: `10.1109/CINTI-MACRo49179.2019.9105245`.
   - **Supports claim:** Details strain-gauge load-cell smart-shelf hardware design and IoT telemetry.

---

## B9(c): YOLO26 and YOLO11 Release & Citation (`\tbd{confirm release and citation for YOLO26 and YOLO11}`)

- **Weights in workspace:** `yolo26n.pt` (5,544,453 bytes) and `yolo11n-pose.pt` (6,255,593 bytes); installed package `ultralytics==8.4.15`.
- **YOLO26 verified (`https://docs.ultralytics.com/models/yolo26/`, `https://arxiv.org/abs/2606.03748`):** Official Ultralytics model family described in G. Jocher, J. Qiu, M. Liu, S. Lyu, F. C. Akyon, and M. E. Kalfaoglu, *"Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models"*, `arXiv:2606.03748` (June 2026), DOI `10.48550/arXiv.2606.03748`. Official Ultralytics docs provide the `@misc{jocher2026ultralyticsyolo26unifiedrealtime, ...}` BibTeX.
- **YOLO11 verified (`https://docs.ultralytics.com/models/yolo11/`):** Released Sep. 27, 2024. Ultralytics docs explicitly state no formal paper was published for YOLO11 and specify citing `@software{yolo11_ultralytics, author={Glenn Jocher and Jing Qiu}, title={Ultralytics YOLO11}, version={11.0.0}, year={2024}, url={https://github.com/ultralytics/ultralytics}}`.
- **Error in existing paper:** Section III-C writes `YOLO26n \cite{yolo}` (citing Redmon et al. 2016 YOLOv1 instead of `jocher2026ultralyticsyolo26unifiedrealtime`), and `\bibitem{ultralytics}` has an informal `2023--2025` software entry instead of the two official Ultralytics citations.

---

## B9(d): Verification of All 19 Existing Bibliography References

| Key | Paper Citation Summary | Verification Result | Source / DOI | Issues Found & Claim Supported |
|---|---|---|---|---|
| `rpc` | Wei et al., arXiv:1901.07249, 2019 | **VERIFIED** | `https://arxiv.org/abs/1901.07249` | Exact match. Supports checkout dataset / vision-only benchmark context. |
| `reidsurvey` | Ye et al., IEEE TPAMI 44(6):2872–2893, 2022 | **VERIFIED** | `10.1109/TPAMI.2021.3054775` | Exact match. Supports deep person re-identification background. |
| `bagoftricks` | Luo et al., CVPR Workshops, 2019 | **VERIFIED** | CVF Open Access (`TRMTMCT`) | Authors/title/venue/year match (no page numbers in CVF volume metadata). Supports Re-ID baseline design. |
| `osnet` | Zhou et al., ICCV, 2019, pp. 3702–3712 | **MINOR PAGE DIFF** | `10.1109/ICCV.2019.00380` | IEEE DOI gives `pp. 3701–3711` (CVF PDF starts at 3702 in some indices; use `3701--3711` for IEEE Xplore consistency). Supports `osnet_x0_25` appearance backbone. |
| `mobilenetv3` | Howard et al., ICCV, 2019, pp. 1314–1324 | **VERIFIED** | `10.1109/ICCV.2019.00140` | Exact match. Supports `mobilenet_v3_small` fallback backbone. |
| `hoi` | Gkioxari et al., CVPR, 2018, pp. 8359–8367 | **VERIFIED** | `10.1109/CVPR.2018.00872` | Exact match. Supports human-object interaction framing. |
| `openpose` | Cao et al., IEEE TPAMI 43(1):172–186, 2021 | **VERIFIED** | `10.1109/TPAMI.2019.2929257` | Exact match. Supports 2D pose estimation background. |
| `hrnet` | Sun et al., CVPR, 2019, pp. 5693–5703 | **PAGE MISMATCH** | `10.1109/CVPR.2019.00584` | IEEE Xplore DOI (`10.1109/CVPR.2019.00584`) lists **`pp. 5686--5696`**, not `5693--5703`. Supports high-resolution pose estimation background. |
| `coco` | Lin et al., ECCV, 2014, pp. 740–755 | **VERIFIED** | `10.1007/978-3-319-10602-1_48` | Exact match. Supports COCO 17-keypoint wrist convention (indices 9, 10). |
| `epnp` | Lepetit et al., IJCV 81(2):155–166, 2009 | **VERIFIED (CODE CITE MISMATCH)** | `10.1007/s11263-008-0152-6` | Bibliographic details match, **however** `services/face_service.py:73` calls `cv2.solvePnP(..., flags=cv2.SOLVEPNP_ITERATIVE)` (iterative Levenberg-Marquardt), NOT EPnP. |
| `pech` | Pech-Pacheco et al., ICPR, 2000 | **VERIFIED (ADD PAGES)** | `10.1109/ICPR.2000.903548` | Exact authors/title/venue (`ICPR-2000`, vol. 3, **pp. 314--317**). Supports Laplacian variance focus/blur metric. |
| `yolo` | Redmon et al., CVPR, 2016, pp. 779–788 | **VERIFIED (MISATTRIBUTED IN TEXT)** | `10.1109/CVPR.2016.91` | Bibliographic details match YOLOv1 (2016), but Sec. III-C cites `\cite{yolo}` directly on `YOLO26n` instead of `jocher2026ultralyticsyolo26unifiedrealtime`. |
| `bytetrack` | Zhang et al., ECCV, 2022 | **VERIFIED (ADD PAGES)** | `10.1007/978-3-031-20047-2_1` | Authors/title/venue/year match (`pp. 1--21`). Supports ByteTrack multi-object tracking. |
| `arcface` | Deng et al., CVPR, 2019, pp. 4690–4699 | **PAGE MISMATCH** | `10.1109/CVPR.2019.00482` | IEEE Xplore DOI (`10.1109/CVPR.2019.00482`) lists **`pp. 4685--4694`**, not `4690--4699`. Supports 512-d ArcFace embeddings. |
| `faiss` | Johnson et al., IEEE Trans. Big Data 7(3):535–547, 2021 | **VERIFIED (INAPPROPRIATE CITATION IN TEXT)** | `10.1109/TBDATA.2019.2921572` | Bibliographic details match FAISS, **but** Sec. IV-A cites `\cite{faiss}` for PostgreSQL `pgvector` SQL similarity search (`"so the search stays in the database \cite{faiss}"`). FAISS is not pgvector. |
| `canny` | Canny, IEEE TPAMI PAMI-8(6):679–698, 1986 | **VERIFIED** | `10.1109/TPAMI.1986.4767851` | Exact match. Supports Canny edge extraction in 9-D Re-ID silhouette. |
| `mqtt` | OASIS, MQTT Version 3.1.1, OASIS Standard, Oct. 2014 | **TLS CERT EXPIRED / UNVERIFIED DIRECTLY** | `http://docs.oasis-open.org/mqtt/mqtt/v3.1.1/os/mqtt-v3.1.1-os.html` | Excluded from `references.bib` per strict rule: direct OASIS spec URLs (`docs.oasis-open.org`, `www.oasis-open.org`) failed TLS verification (expired cert on 2026-12-15); only OASIS MQTT TC page (`groups.oasis-open.org`) loaded. Team should verify or cite the ISO/IEC 20922:2016 standard if needed. |
| `ultralytics` | G. Jocher et al., Ultralytics YOLO, 2023–2025 | **REPLACED BY OFFICIAL DOCS** | `https://docs.ultralytics.com/models/yolo11/`, `arXiv:2606.03748` | Replaced with the exact official `yolo11_ultralytics` and `jocher2026ultralyticsyolo26unifiedrealtime` entries per B9(c). |
| `retina` | Deng et al., CVPR, 2020 | **VERIFIED (ADD PAGES)** | `10.1109/CVPR42600.2020.00525` | Exact match (`pp. 5202--5211`). Supports InsightFace single-shot face detector background. |
