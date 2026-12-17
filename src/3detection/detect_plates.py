import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

SRC_ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from path_resolver import MODELS_DIR, WorkspacePaths, resolve_dataset_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Detect licence plates inside the workspace ROI")
    p.add_argument("--dataset-dir", type=Path, default=None)
    return p.parse_args()


def roi_norm_to_pixels(roi_norm_points: list[dict], width: int, height: int) -> np.ndarray:
    pts = []
    for p in roi_norm_points:
        pts.append([int(p["x"] * width), int(p["y"] * height)])
    return np.array(pts, dtype=np.int32)


def centroid_inside_roi(cx: float, cy: float, roi_poly: np.ndarray) -> bool:
    return cv2.pointPolygonTest(roi_poly, (float(cx), float(cy)), False) >= 0


ARGS = parse_args()
DATASET_DIR = resolve_dataset_dir(ARGS.dataset_dir)
PATHS = WorkspacePaths.from_dataset_dir(DATASET_DIR)
PATHS.ensure_workspace_dirs()

DATA_DIR = PATHS.dataset_dir
ROI_FILE = PATHS.resolve_roi_file()
OUT_CSV = PATHS.plate_centroids_csv
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_DIR / "license-plate-finetune-v1l.pt"
model = YOLO(str(MODEL_PATH))

exts = ("*.jpg", "*.jpeg", "*.png")
image_paths = []
for ext in exts:
    image_paths.extend(DATA_DIR.glob(ext))

image_paths = sorted(image_paths)
if not image_paths:
    raise FileNotFoundError(f"No images found in {DATA_DIR}")

if not ROI_FILE.exists():
    raise FileNotFoundError(f"ROI file does not exist: {ROI_FILE}")

roi_norm = json.loads(ROI_FILE.read_text(encoding="utf-8"))
if not isinstance(roi_norm, list) or len(roi_norm) < 3:
    raise ValueError("Invalid ROI. A list of >= 3 points was expected.")

print(f"Images found: {len(image_paths)}")
print(f"ROI usada: {ROI_FILE}")

rows = []
total_detections = 0
total_outside_roi = 0

for i, img_path in enumerate(image_paths):
    if i % 200 == 0:
        print(f"Procesando {i}/{len(image_paths)}...")

    img = cv2.imread(str(img_path))
    if img is None:
        continue

    height, width = img.shape[:2]
    roi_poly = roi_norm_to_pixels(roi_norm, width, height)

    results = model.predict(
        source=img,
        imgsz=1088,
        conf=0.30,
        verbose=False,
        device=0,
    )

    result = results[0]
    if result.boxes is None or len(result.boxes) == 0:
        continue

    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()

    for (x1, y1, x2, y2), score in zip(boxes, confs):
        total_detections += 1

        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        if not centroid_inside_roi(cx, cy, roi_poly):
            total_outside_roi += 1
            continue

        rows.append(
            {
                "image_id": img_path.name,
                "x_platecen": float(cx),
                "y_platecen": float(cy),
                "conf": float(score),
                "cluster": -1,
                "plaza_id": -1,
            }
        )

df = pd.DataFrame(rows)
if df.empty:
    df = pd.DataFrame(
        columns=[
            "image_id",
            "x_platecen",
            "y_platecen",
            "conf",
            "cluster",
            "plaza_id",
        ]
    )

df.to_csv(OUT_CSV, index=False)

print(f"\nCSV saved at {OUT_CSV}")
print(f"Detecciones YOLO totales: {total_detections}")
print(f"Detections outside the ROI discarded: {total_outside_roi}")
print(f"Final detections inside the ROI: {len(df)}")
