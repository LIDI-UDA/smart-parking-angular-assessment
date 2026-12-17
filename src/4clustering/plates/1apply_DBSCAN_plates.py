import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import DBSCAN

SRC_ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pipeline_config import (
    describe_config_sources,
    load_pipeline_config,
    require_config_section,
)
from path_resolver import WorkspacePaths, resolve_dataset_dir

# -----------------------
# CONFIG
# -----------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Apply DBSCAN to plate centroids")
    p.add_argument("--dataset-dir", type=Path, default=None)
    return p.parse_args()


ARGS = parse_args()
DATASET_DIR = resolve_dataset_dir(ARGS.dataset_dir)
PATHS = WorkspacePaths.from_dataset_dir(DATASET_DIR)
PATHS.ensure_workspace_dirs()

CSV_INPUT = PATHS.plate_centroids_csv
CSV_OUTPUT = PATHS.plate_dbscan_csv
ROI_FILE = PATHS.resolve_roi_file()
IMAGE_BASE = PATHS.resolve_empty_image()

CONFIG, CONFIG_SOURCES = load_pipeline_config(PATHS)
print(describe_config_sources(PATHS, CONFIG_SOURCES))

plates_cfg = require_config_section(
    CONFIG,
    ("clustering", "plates", "dbscan"),
    "clustering.plates.dbscan",
)

EPS = float(plates_cfg["eps"])
MIN_SAMPLES = int(plates_cfg["min_samples"])
N_JOBS = int(plates_cfg.get("n_jobs", 1))

print(f"Plate DBSCAN parameters: eps={EPS}, min_samples={MIN_SAMPLES}, n_jobs={N_JOBS}")


def roi_norm_to_pixels(roi_norm_points: list[dict], width: int, height: int) -> np.ndarray:
    pts = []
    for p in roi_norm_points:
        pts.append([int(p["x"] * width), int(p["y"] * height)])
    return np.array(pts, dtype=np.int32)


def point_inside_roi(x: float, y: float, roi_poly: np.ndarray) -> bool:
    return cv2.pointPolygonTest(roi_poly, (float(x), float(y)), False) >= 0

# -----------------------
# LOAD
# -----------------------
rows = []
points = []
discarded_outside_roi = 0

img = cv2.imread(str(IMAGE_BASE))
if img is None:
    raise FileNotFoundError(f"Could not load the base image: {IMAGE_BASE}")

height, width = img.shape[:2]
roi_norm = json.loads(ROI_FILE.read_text(encoding="utf-8"))
if not isinstance(roi_norm, list) or len(roi_norm) < 3:
    raise ValueError("Invalid ROI. A list of >= 3 points was expected.")
roi_poly = roi_norm_to_pixels(roi_norm, width, height)

with CSV_INPUT.open(newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames

    if fieldnames is None:
        raise RuntimeError("Empty CSV or missing header.")

    for col in ("x_platecen", "y_platecen", "cluster"):
        if col not in fieldnames:
            raise RuntimeError(f"Missing column '{col}' in the CSV.")

    for r in reader:
        x = float(r["x_platecen"])
        y = float(r["y_platecen"])
        if not point_inside_roi(x, y, roi_poly):
            discarded_outside_roi += 1
            continue

        rows.append(r)
        points.append([x, y])

X = np.array(points, dtype=np.float32)

if len(X) == 0:
    raise RuntimeError("There are no points to cluster.")

# -----------------------
# DBSCAN
# -----------------------
labels = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES, n_jobs=N_JOBS).fit_predict(X)

# -----------------------
# UPDATE cluster column
# -----------------------
for r, lab in zip(rows, labels):
    r["cluster"] = str(int(lab))  # -1 remains noise

# -----------------------
# SAVE new file
# -----------------------
with CSV_OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

# -----------------------
# SUMMARY
# -----------------------
n_noise = int((labels == -1).sum())
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

print(f"Nuevo CSV generado: {CSV_OUTPUT}")
print(f"Points outside the ROI discarded before DBSCAN: {discarded_outside_roi}")
print(f"eps={EPS} | clusters={n_clusters} | noise={n_noise} | total={len(labels)}")
