import argparse
import cv2
import csv
import json
import numpy as np
from pathlib import Path
import sys
from ultralytics import YOLO
from datetime import datetime

SRC_ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from path_resolver import MODELS_DIR, WorkspacePaths, resolve_dataset_dir

# ==========================================================
# OBJECTIVE
# - Detect vehicles (YOLO) in the dataset images
# - Filter detections: ONLY inside the ROI (centroid)
# - Export a CSV with the columns:
#   fecha_hora, nombre_imagen, plaza_id(-1), x_cen, y_cen, cluster(-1),
#   bbox_perimetro, dist_lateral, dist_frontal, corners bbox (x1..x4)
# - Sort detections by (dist_frontal, dist_lateral) for consistency
# ==========================================================

# -----------------------------
# Performance configuration
# -----------------------------
USE_BATCH = True
BATCH = 16          # 8 GB VRAM -> 16 usually works; if it crashes, lower it to 8 (GPU only)
IMG_SIZE = 1088
CONF = 0.45
IOU = 0.60
DEVICE = 0          # 0 selects the GPU; if there is no GPU or PyTorch has problems, "cpu" can be used
HALF = True         # FP16 (faster).

# -----------------------------
# Paths
# -----------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Detect vehicles and export centroids inside the ROI")
    p.add_argument("--dataset-dir", type=Path, default=None)
    return p.parse_args()


ARGS = parse_args()
DATASET_DIR = resolve_dataset_dir(ARGS.dataset_dir)
PATHS = WorkspacePaths.from_dataset_dir(DATASET_DIR)
PATHS.ensure_workspace_dirs()

DATA_DIR = PATHS.dataset_dir
ROI_FILE = PATHS.resolve_roi_file()
OUT_CSV = PATHS.centroids_bbox_roi_csv #"centroids_bbox_ROI_batch16.csv"
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

# -----------------------------
# YOLO model
# -----------------------------
model = YOLO(str(MODELS_DIR / "yolo12l.pt"))

# List of images
img_paths = sorted(DATA_DIR.glob("*.jpg"))
if not img_paths:
    print(f"No jpg images in {DATA_DIR}")
    raise SystemExit(1)

print(f"Number of images to process: {len(img_paths)}")
print(f"ROI: {ROI_FILE}")
print(f"Output CSV: {OUT_CSV}")
print(f"GPU: device={DEVICE}, half={HALF}, batch={BATCH if USE_BATCH else 1}")

# -----------------------------
# Load normalized ROI
# -----------------------------
if not ROI_FILE.exists():
    raise FileNotFoundError(f"ROI file does not exist: {ROI_FILE}")

roi_norm = json.loads(ROI_FILE.read_text(encoding="utf-8"))
if not isinstance(roi_norm, list) or len(roi_norm) < 3:
    raise ValueError("Invalid ROI. A list of >=3 points {'x','y'} was expected.")

# ----------------------------------
# Helper functions
# ----------------------------------
def clamp_bbox(x1, y1, x2, y2, w, h):
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(0, min(w, x2))
    y2 = max(0, min(h, y2))
    return x1, y1, x2, y2

def get_datetime(img_path: Path):
    name = img_path.stem
    parts = name.split("_")
    if len(parts) < 3:
        raise ValueError(f"File name does not match the expected format: {img_path.name}")

    date_part = parts[-2]
    time_part = parts[-1].replace("-", ":")
    dt_str = f"{date_part} {time_part}"
    dt = datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S")
    return dt.isoformat(sep=" ")

def roi_norm_to_pixels(roi_norm_points, w, h):
    pts = []
    for p in roi_norm_points:
        pts.append([int(p["x"] * w), int(p["y"] * h)])
    return np.array(pts, dtype=np.int32)

def centroid_inside_roi(cx, cy, roi_poly):
    return cv2.pointPolygonTest(roi_poly, (float(cx), float(cy)), False) >= 0

def bbox_perimeter(x1, y1, x2, y2):
    bw = max(0, x2 - x1)
    bh = max(0, y2 - y1)
    return int(2 * (bw + bh))

def roi_axes_pca(roi_poly):
    pts = roi_poly.astype(np.float32)
    mean = pts.mean(axis=0)
    centered = pts - mean

    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eig(cov)

    idx = np.argsort(eigvals)[::-1]
    u = eigvecs[:, idx[0]].astype(np.float32)
    v = eigvecs[:, idx[1]].astype(np.float32)

    u = u / (np.linalg.norm(u) + 1e-9)
    v = v / (np.linalg.norm(v) + 1e-9)

    proj_u = pts @ u
    proj_v = pts @ v
    origin = pts[np.argmin(proj_u + 0.05 * proj_v)]
    return u, v, origin

def distances_frontal_lateral(cx, cy, u, v, origin):
    p = np.array([cx, cy], dtype=np.float32)
    rel = p - origin
    dist_frontal = float(rel @ u)
    dist_lateral = float(rel @ v)
    return dist_lateral, dist_frontal

# -----------------------------
# Warm-up (avoids the slow first call)
# -----------------------------
try:
    _ = model.predict(
        source=str(img_paths[0]),
        imgsz=IMG_SIZE,
        conf=CONF,
        iou=IOU,
        device=0,
        half=HALF,
        classes=[2],
        verbose=False
    )
    print("Warmup OK")
except Exception as e:
    print(f"[WARN] Warm-up failed (can be ignored): {e}")

# ==========================================================
# MAIN
# ==========================================================
rows = 0

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "fecha_hora",
        "nombre_imagen",
        "plaza_id",
        "x_cen", "y_cen",
        "cluster",
        "bbox_perimetro",
        "dist_lateral",
        "dist_frontal",
        "x1", "y1", "x2", "y2,",
        "x3", "y3", "x4", "y4"
    ])

    if not USE_BATCH:
        # ---- Classic mode (1 image per predict call) ----
        for idx, img_path in enumerate(img_paths, start=1):
            if idx == 1 or idx % 50 == 0 or idx == len(img_paths):
                pct = (idx / len(img_paths)) * 100
                print(f"Progreso: {idx}/{len(img_paths)} ({pct:.1f}%)")

            img = cv2.imread(str(img_path))
            if img is None:
                continue

            h, w = img.shape[:2]
            try:
                fecha_hora = get_datetime(img_path)
            except ValueError as e:
                print(f"[WARN] {e} -> image skipped")
                continue

            roi_poly = roi_norm_to_pixels(roi_norm, w, h)
            u, v, origin = roi_axes_pca(roi_poly)

            results = model.predict(
                source=img,
                imgsz=IMG_SIZE,
                conf=CONF,
                iou=IOU,
                device=DEVICE,
                half=HALF,
                classes=[2],
                verbose=False,
            )[0]

            if results.boxes is None or len(results.boxes) == 0:
                continue

            boxes = results.boxes.xyxy.cpu().numpy().astype(int)
            detections = []

            for (x1, y1, x2, y2) in boxes:
                x1, y1, x2, y2 = clamp_bbox(x1, y1, x2, y2, w, h)
                if x2 <= x1 or y2 <= y1:
                    continue

                x_cen = int((x1 + x2) / 2)
                y_cen = int((y1 + y2) / 2)

                if not centroid_inside_roi(x_cen, y_cen, roi_poly):
                    continue

                perim = bbox_perimeter(x1, y1, x2, y2)
                dist_lat, dist_fro = distances_frontal_lateral(x_cen, y_cen, u, v, origin)
                dist_lat = round(dist_lat, 3)
                dist_fro = round(dist_fro, 3)

                row = [
                    fecha_hora, img_path.name, -1,
                    x_cen, y_cen, -1,
                    perim, dist_lat, dist_fro,
                    x1, y1,
                    x2, y1,
                    x2, y2,
                    x1, y2
                ]
                detections.append((dist_fro, dist_lat, row))

            detections.sort(key=lambda t: (t[0], t[1]))
            for _, __, row in detections:
                writer.writerow(row)
                rows += 1

    else:
        # ---- Batch mode (much faster) ----
        for start in range(0, len(img_paths), BATCH):
            batch_paths = img_paths[start:start + BATCH]
            pct = ((start + len(batch_paths)) / len(img_paths)) * 100
            print(f"Progreso: {start + len(batch_paths)}/{len(img_paths)} ({pct:.1f}%)")

            batch_results = model.predict(
                source=[str(p) for p in batch_paths],
                imgsz=IMG_SIZE,
                conf=CONF,
                iou=IOU,
                device=DEVICE,
                half=HALF,
                classes=[2],
                verbose=False,
            )

            for img_path, results in zip(batch_paths, batch_results):
                img = cv2.imread(str(img_path))
                if img is None:
                    continue

                h, w = img.shape[:2]
                try:
                    fecha_hora = get_datetime(img_path)
                except ValueError as e:
                    print(f"[WARN] {e} -> image skipped")
                    continue

                roi_poly = roi_norm_to_pixels(roi_norm, w, h)
                u, v, origin = roi_axes_pca(roi_poly)

                if results.boxes is None or len(results.boxes) == 0:
                    continue

                boxes = results.boxes.xyxy.cpu().numpy().astype(int)
                detections = []

                for (x1, y1, x2, y2) in boxes:
                    x1, y1, x2, y2 = clamp_bbox(x1, y1, x2, y2, w, h)
                    if x2 <= x1 or y2 <= y1:
                        continue

                    x_cen = int((x1 + x2) / 2)
                    y_cen = int((y1 + y2) / 2)

                    if not centroid_inside_roi(x_cen, y_cen, roi_poly):
                        continue

                    perim = bbox_perimeter(x1, y1, x2, y2)

                    dist_lat, dist_fro = distances_frontal_lateral(x_cen, y_cen, u, v, origin)
                    dist_lat = round(dist_lat, 3)
                    dist_fro = round(dist_fro, 3)

                    row = [
                        fecha_hora, img_path.name, -1,
                        x_cen, y_cen, -1,
                        perim, dist_lat, dist_fro,
                        x1, y1,
                        x2, y1,
                        x2, y2,
                        x1, y2
                    ]
                    detections.append((dist_fro, dist_lat, row))

                detections.sort(key=lambda t: (t[0], t[1]))
                for _, __, row in detections:
                    writer.writerow(row)
                    rows += 1

print("\nCSV generado correctamente . . .")
print(f"Total detections (rows): {rows}")
print(f"File name: {OUT_CSV}")
