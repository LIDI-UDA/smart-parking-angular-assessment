# Pipeline description and parameters

This document maps each stage of the code to the manuscript and lists the parameters used in the reported experiments.
All values are shared by both cameras unless stated otherwise; only the ROI polygons are camera specific.

## 1. Execution order

| Step | Script | Main output (inside the workspace) |
|---|---|---|
| 1 | `src/1def_roi/def_ROI.py` | `rois/roi.json` |
| 2 | `src/1def_roi/def_negativeROI.py` | `rois/roi_negativa.json` |
| 3 | `src/2clear_dataset/detect_outliers.py`, `delet_outliers.py` | blacklist of frames, cleaned `data/` |
| 4 | `src/3detection/get_centroids_ROI.py` | `results_detection/centroids_bbox_ROI.csv` |
| 5 | `src/4clustering/cars/1detect_clusters.py` | scaled-DBSCAN labels for vehicle centroids |
| 6 | `src/4clustering/cars/2del_noise.py` | centroids without noise |
| 7 | `src/4clustering/cars/3order_by_plazaID.py` | slot identifiers ordered left to right |
| 8 | `src/3detection/detect_plates.py` | `clustering_plates/plates_centroids_v1l.csv` |
| 9 | `src/4clustering/plates/1apply_DBSCAN_plates.py` | plate clusters |
| 10 | `src/4clustering/plates/2asignar_plazaID.py` | plate clusters aligned with vehicle slots |
| 11 | `src/5convexhull/convexhull.py` | `artifacts/zonas_convex.pkl` (hull, buffer, centroid, axis per slot) |
| 12 | `src/6pca/PCA_plateCentroids_bboxes.py` | `PCA/pca_projection_errors_by_point.csv` |
| 13 | `src/7mad/mad.py` | `MAD/orientacion_clasificada.csv` |
| 14 | `src/pipeline_runner.py`, `src/test_real_time*.py`, `src/8inference/` | per-frame classification with the calibrated artifacts |

All comments, docstrings, console/log messages and help texts in the source code are in English. Identifiers that define
file formats or outputs were intentionally left unchanged so that the code stays compatible with existing data: the
CSV column names (e.g. `plaza_id`, `x_cen`, `x_platecen`, `nombre_imagen`, `fecha_hora`) and the class labels
written to the output files (`Bien estacionado`, `Mal posicionado`, `Mal estacionado`, `Sin placa`, `No permitido`,
`Circulando`).

Folder and file names that contain Spanish words (`plaza` = parking slot, `placa` = licence plate,
`zonas_convex` = convex zones) are kept for compatibility with the original thesis code.

## 2. Class names

| Manuscript | Label produced by the code | Rule |
|---|---|---|
| Properly Parked | `Bien estacionado (normal)` | Centroid inside the hull and θ<sub>n</sub> ≤ *T*<sub>1</sub> |
| Irregularly Parked | `Mal posicionado (estacionamiento irregular)` | Centroid inside the hull and *T*<sub>1</sub> < θ<sub>n</sub> ≤ *T*<sub>2</sub> |
| Improperly Parked (angular) | `Mal estacionado` | Centroid inside the hull and θ<sub>n</sub> > *T*<sub>2</sub> |
| Improperly Parked (spatial) | `Mal estacionado` | Centroid outside the hull of every slot |
| No Plate | per-detection output | Vehicle in a slot without an associated plate; no angle |
| Not Allowed | per-detection output | COCO class 3 (motorcycles) |
| Circulating | per-detection output | Vehicle in the general parking area but not parked in any slot |

## 3. Parameters

| Component | Parameter | Value |
|---|---|---|
| Vehicle detector (YOLOv12l, COCO) | confidence / image size / precision | 0.45 / 1088 / FP16 |
| Cleaning detector (YOLOv26s, COCO) | confidence / image size / overlap with negative ROI | 0.15 / 1280 / 20 % |
| Plate detector (YOLOv11, `license-plate-Finetune-v1l`) | confidence / IoU / image size | 0.30 / 0.70 / 1088 |
| Vehicle DBSCAN | `scale_x`, `scale_y`, `eps`, `min_samples` | 13.8, 155.0, 1.45, 35 |
| Vehicle cluster refinement | outlier rule | distance to centroid > μ + 2σ removed |
| Plate DBSCAN | `eps`, `min_samples` | 75, 10 |
| Convex hull | adaptive buffer | *b* = 1.5 σ<sub>d</sub> |
| PCA axis | points | vehicle centroids + at most 600 sampled plate centroids per slot |
| Angle | definition | θ<sub>n</sub> between **w** = *c*<sub>plate</sub> − *c*<sub>slot</sub> and the PCA axis, folded to [0°, 90°]; *c*<sub>slot</sub> is the historical slot centroid |
| Thresholds | robust scale | σ<sub>r</sub> = 1.4826 · MAD per slot |
| Thresholds | limits | *T*<sub>1</sub> = median + 1.35 σ<sub>r</sub>, *T*<sub>2</sub> = median + 3 σ<sub>r</sub> |

Plate DBSCAN note: `eps` = 100 produces the same six clusters for Camera 1 but only four clusters (instead of eight)
for Camera 2, which is why `eps` = 75 is used for both cameras.

## 4. Data acquisition

Two fixed IP cameras (IP66, 1920 × 1080, 25 FPS, 4 mm focal length, infrared illumination), elevated mounting.
One frame is extracted every minute (1 of every 1,500 frames), from 06:00 to 22:00, on eight weekdays (21–23 and
26–30 June 2023). After cleaning, 12,272 valid frames and 36,808 vehicle detections remain.
