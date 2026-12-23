# Task B8: Hardware Bill of Materials (BOM) & Cost Reduction Analysis

**Status:** `NOT FOUND` — No component price list, purchase invoices, vendor URLs, or reference overhead-camera/LiDAR system cost sheet exist anywhere in the workspace.

## 1. Prototype Bill of Materials (Observed Hardware Components in Code/Paper)

| Component | Qty | Specification Observed in Code / Paper | Unit Price (INR / USD) | Total Price | Invoice / Purchase URL |
|---|---:|---|---:|---:|---|
| Edge Compute Node (mini-PC) | 1 | CPU-only mini-PC running Flask, YOLO26n, YOLO11n-Pose, InsightFace, PostgreSQL, MQTT (Paper Sec. V-A) | `NOT FOUND` | `NOT FOUND` | *Team to supply* |
| Entry/Exit Camera (CAM1) | 1 | Consumer USB webcam or IP camera (640x480, `vision_pipeline.py:130-131`) | `NOT FOUND` | `NOT FOUND` | *Team to supply* |
| Shelf Camera (CAM2) | 1 | Consumer USB webcam or IP camera (640x480, `vision_pipeline.py:130-131`) | `NOT FOUND` | `NOT FOUND` | *Team to supply* |
| Microcontroller | 1 | ESP32 dev board running `firmware_hx711_esp32.ino` at 115200 baud | `NOT FOUND` | `NOT FOUND` | *Team to supply* |
| Load-Cell Amplifier | 1 | HX711 24-bit ADC module (`DOUT=16`, `SCK=17`, `firmware_hx711_esp32.ino:17-18`) | `NOT FOUND` | `NOT FOUND` | *Team to supply* |
| Strain-Gauge Load Cell(s) | 1+ | 4-wire 5 kg strain-gauge load cell(s) (Paper Sec. V-A) | `NOT FOUND` | `NOT FOUND` | *Team to supply* |
| Shelf Enclosure / Wiring / USB Cable | 1 set | Mounting plates, jumper wires, USB-UART cable | `NOT FOUND` | `NOT FOUND` | *Team to supply* |
| **Total Prototype BOM ($C_{\text{ShopFlow}}$)** | — | — | — | **`NOT FOUND`** | — |

## 2. Reference Overhead Camera / Depth-Sensor System Cost ($C_{\text{ref}}$)

- **Workspace status:** `NOT FOUND` — No cited industry/academic BOM or store deployment cost breakdown for an overhead camera grid is present in the workspace.
- **Note on comparison scope:** To make a fair apples-to-apples comparison, the team must either normalize **per instrumented shelf/bay** or for an **equivalent small-store floorplan** (e.g., matching camera count, depth sensors, local GPU server, and installation/cabling from a verifiable vendor quote or published study).

## 3. Exact Arithmetic Formula Required Once Prices Are Supplied

$$\text{Relative Cost} = \frac{C_{\text{ShopFlow}}}{C_{\text{ref}}}, \qquad \text{Cost Reduction (\%)} = \left(1 - \frac{C_{\text{ShopFlow}}}{C_{\text{ref}}}\right) \times 100\%$$

To satisfy the paper's current claim of `$<0.15$` relative cost (`>85%` reduction), the team must verify from real invoices + a citable reference cost that $\frac{C_{\text{ShopFlow}}}{C_{\text{ref}}} < 0.15$. Otherwise, update the Abstract, Section I, Table I, and Section VII to match the exact measured ratio.

## 4. What the Team Must Supply
1. Itemized invoices / catalog URLs with dates and currency for every prototype component above.
2. A verifiable cost basis (published paper, vendor datasheet/BOM, or store quote) for the commercial overhead camera-grid baseline normalized to the same coverage footprint.
