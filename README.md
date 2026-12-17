# Vision-Based Automated Detection and Angular Assessment of Parking Violations in Smart University Campuses

Research code accompanying the manuscript

> B. A. Juca Salinas, M. Orellana, P. S. García-Montero and J. L. Zambrano-Martinez,
> *Vision-Based Automated Detection and Angular Assessment of Parking Violations in Smart University Campuses*.
> Computer Science Research & Development Laboratory (LIDI), Universidad del Azuay, Cuenca, Ecuador.
> (Under review; citation details will be added upon publication, see `CITATION.cff`.)

The repository is the implementation of a modular prototype that grades the **parking posture** of vehicles from
fixed surveillance cameras. Unlike occupancy-oriented systems, it assesses *how* a vehicle sits in its slot: the slot
geometry and its habitual orientation are learned from the recorded detections, and each vehicle is graded by its
angular deviation from the habitual pose of its slot. The prototype is intended as a **screening tool with human
review**, not as an automatic enforcement system.

The repository originates from the undergraduate thesis project (Computer Science Engineering, Universidad del Azuay);
it has been reorganised and documented so that it matches the terminology and the parameters of the manuscript.

## 1. Method in brief

| Stage | Purpose | Module | Manuscript |
|---|---|---|---|
| 1. ROI definition | Main and negative (aisle) regions of interest | `src/1def_roi/` | Sec. 3.2 (Regions of Interest) |
| 2. Dataset cleaning | Remove frames with vehicles in the negative ROI (YOLOv26s, 20 % overlap) | `src/2clear_dataset/` | Sec. 3.2 (Data Cleaning) |
| 3. Detection | Vehicles (YOLOv12l) and licence plates (YOLOv11 plate detector); only plate *positions* are used | `src/3detection/` | Secs. 3.2 and 3.3 |
| 4. Slot discovery | Anisotropic DBSCAN on vehicle centroids; DBSCAN on plate centroids; left-to-right slot identifiers | `src/4clustering/` | Sec. 3.2 (DBSCAN-Based Spatial Clustering) |
| 5. Slot geometry | Convex hull with adaptive buffer *b* = 1.5 σ<sub>d</sub> | `src/5convexhull/` | Sec. 3.2 (Convex Hull and Adaptive Buffering) |
| 6. Reference axis | PCA axis of vehicle centroids and a sample (≤ 600) of plate centroids | `src/6pca/` | Sec. 3.2 (Reference Orientation via PCA) |
| 7. Angular grading | θ<sub>n</sub> from the **historical slot centroid** and the PCA axis, folded to [0°, 90°]; slot-specific MAD thresholds *T*<sub>1</sub> = median + 1.35 σ<sub>r</sub>, *T*<sub>2</sub> = median + 3 σ<sub>r</sub> | `src/7mad/` | Sec. 3.2 (MAD Thresholding) |
| 8. Inference | Classification of new frames with the calibrated artifacts | `src/8inference/`, `src/test_real_time*.py` | Sec. 3.3 |

Detailed descriptions, the mapping of code labels to the manuscript classes and all parameter values are in
[`docs/PIPELINE.md`](docs/PIPELINE.md).

## 2. Main results reported in the manuscript

Evaluation on 80 images (226 vehicles, 222 with a majority label from three raters):

| Metric | Value |
|---|---|
| Accuracy | 82.88 % (95 % Wilson CI 77.4–87.3) |
| Weighted Cohen's κ (prototype vs. majority) | 0.56 (95 % CI 0.42–0.69) |
| Fleiss' κ among the three raters | 0.31 |
| Improperly Parked: recall / precision | 0.92 / 0.55 |
| Irregularly Parked: F1 | 0.43 |

Aggregated tables are provided in [`results/`](results/) (confusion matrix, per-class metrics, per-slot thresholds).
The intermediate class is ambiguous (inter-rater agreement is only fair), and the angular *Improperly Parked* class
has not been validated against human labels; see the limitations in the manuscript and in
[`docs/EVALUATION.md`](docs/EVALUATION.md).

## 3. Repository layout

```text
.
├── config/                  # Global parameters (defaults.yaml) and documentation of the configuration layers
├── src/                     # Pipeline (numbered modules follow the order of execution)
├── examples/
│   └── synthetic_demo.py    # Self-contained demonstration of the angular grading on simulated data
├── results/                 # Aggregated results only (no per-detection data)
├── docs/                    # PIPELINE.md, DATA.md, EVALUATION.md, REPRODUCIBILITY.md
├── workspaces/              # Per-camera working directories (empty skeleton; contents are not distributed)
├── models/                  # Place the model weights here (not distributed)
├── requirements.txt
└── CITATION.cff
```

The source code is documented in English; only the data-format identifiers (CSV column names and output class labels) keep their
original Spanish names for compatibility (see `docs/PIPELINE.md`).

## 4. Installation

Python 3.10 or later is recommended. The reported experiments used a server with three NVIDIA RTX A4000 GPUs (16 GB each).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Required models (not distributed)

| File in `models/` | Use | Source |
|---|---|---|
| `yolo12l.pt` | Vehicle detection | Ultralytics YOLO (COCO pre-trained), no fine-tuning |
| `yolo26s.pt` | Negative-ROI cleaning | Ultralytics YOLO (COCO pre-trained), no fine-tuning |
| `license-plate-finetune-v1l.pt` | Licence-plate detection | Public model by *morsetechlab* (YOLOv11), used without further training |

Please check the licence of each model before use; Ultralytics models are released under AGPL-3.0.

## 5. Usage

The scripts expect a *workspace* per camera that contains the input frames (see
[`workspaces/README.md`](workspaces/README.md)). Frames are not provided (Section 7).

```bash
# Interactive menu: ROI definition, cleaning, clustering, hulls, PCA, MAD, offline run, real-time test
python src/pipeline_runner.py --dataset-dir workspaces/<camera>/data

# Individual stages, for example the final calibration step
python src/7mad/mad.py --dataset-dir workspaces/<camera>/data
```

The detection scripts use `device=0` (first GPU); change it to `"cpu"` for CPU-only execution (much slower).
Parameters are resolved in three layers (built-in defaults, `config/defaults.yaml`, per-camera
`workspaces/<camera>/config/pipeline.yaml`); the values in `defaults.yaml` are those of the manuscript and are
shared by both cameras.

Without any data, the grading logic can be inspected with:

```bash
python examples/synthetic_demo.py
```

## 6. Reproducibility notes

* The stored per-detection files reproduce the slot structure exactly: the vehicle and plate DBSCAN settings return the
  six clusters of Camera 1 and the eight clusters of Camera 2 (adjusted Rand index = 1.0).
* The PCA axis uses a random sample of at most 600 plate centroids per slot; fix the random seed to obtain identical
  thresholds across runs (class shares varied by up to about 1.3 percentage points across seeds in our checks).
* Latency was **not** measured; the prototype analyses one frame per minute (1 of every 1,500 frames of a 25 FPS stream).

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for details.

## 7. Data availability and privacy

The surveillance frames, the licence-plate crops and the per-detection CSV files (vehicle and plate centroids) contain
sensitive information about a university car park and are **not** included; this repository contains no images,
no plate crops, no ROI polygons of the monitored site and no trained artifacts. Licence-plate numbers are never read
or stored: the plate detector is used only to obtain the *position* of the plate. The data schemas are documented in
[`docs/DATA.md`](docs/DATA.md) so that the pipeline can be applied to other sites.

## 8. Known limitations

Single campus, two cameras and eight weekdays; no temporal hold-out; the angle is measured in the image plane
(rotation and lateral displacement are mixed, perspective is not rectified); pre-trained detectors without
fine-tuning; raters belong to the same institution as the authors; the frame-level shares are strongly
autocorrelated within parking episodes. The full list is given in the Discussion of the manuscript.

## 9. Citation and licence

Please cite the manuscript (see `CITATION.cff`) when using this code. The licence of the code is stated in the
`LICENSE` file once the authors have selected it.

## 10. Contact

Computer Science Research & Development Laboratory (LIDI), Universidad del Azuay, Cuenca, Ecuador.
Corresponding authors: B. A. Juca Salinas (juca.bryan@es.uazuay.edu.ec), M. Orellana (marore@uazuay.edu.ec).
