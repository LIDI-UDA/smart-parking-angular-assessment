import argparse
import cv2
import json
from pathlib import Path
import sys
from ultralytics import YOLO
import numpy as np

SRC_ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from path_resolver import MODELS_DIR, WorkspacePaths, resolve_dataset_dir

# ----------------------------------
# CONFIGURATION
# ----------------------------------
IMG_SIZE = 1280
CONF_THRESHOLD = 0.15
IOU_THRESHOLD = 0.60
CLASSES = [2]                 # car class only
OVERLAP_THRESHOLD = 0.20      # minimum overlap percentage required to add an image to the blacklist
DRAW_DEBUG = True

# Save a few samples even if they are not outliers, to check how the detections behave
# ----------------------------------
# PATHS
# ----------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Detect outliers using the negative ROI")
    p.add_argument("--dataset-dir", type=Path, default=None)
    return p.parse_args()


ARGS = parse_args()
DATASET_DIR = resolve_dataset_dir(ARGS.dataset_dir)
PATHS = WorkspacePaths.from_dataset_dir(DATASET_DIR)
PATHS.ensure_workspace_dirs()

DATA_DIR = PATHS.dataset_dir
ROI_FILE = PATHS.resolve_negative_roi_file()

REVIEW_OUT_DIR = PATHS.review_outliers_dir
REVIEW_OUT_DIR.mkdir(parents=True, exist_ok=True)

BLACKLIST_FILE = PATHS.blacklist_file

# ----------------------------------
# LOAD the already normalized ROI
# ----------------------------------
with open(ROI_FILE, "r", encoding="utf-8") as f:
    roi_norm = json.load(f)

def polygon_to_pixels(poly_norm, w, h):
    pts = []
    for p in poly_norm:
        x = int(round(p["x"] * w))
        y = int(round(p["y"] * h))
        pts.append([x, y])
    return np.array(pts, dtype=np.int32)

# ----------------------------------
# YOLO MODEL
# ----------------------------------
model = YOLO(str(MODELS_DIR / "yolo26s.pt"))

# ----------------------------------
# UTILITIES
# ----------------------------------
def clamp_bbox(x1, y1, x2, y2, w, h):
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(0, min(w, x2))
    y2 = max(0, min(h, y2))
    return x1, y1, x2, y2

def bbox_area(x1, y1, x2, y2):
    return max(0, x2 - x1) * max(0, y2 - y1)

# ----------------------------------
# LIST OF IMAGES (for progress reporting)
# ----------------------------------
img_paths = sorted(DATA_DIR.glob("*.jpg"))
if not img_paths:
    print(f"❌ No .jpg files in: {DATA_DIR}")
    raise SystemExit(1)

total_imgs = len(img_paths)
print(f"📂 Images found: {total_imgs}")

# ----------------------------------
# PROCESS
# ----------------------------------
blacklist = []
stats = {
    "processed": 0,
    "unreadable": 0,
    "images_with_car": 0,
    "images_blacklisted": 0,
    "total_car_dets": 0,
    "outlier_car_dets": 0,
    "valid_car_dets": 0,
}


for idx, img_path in enumerate(img_paths, start=1):
    stats["processed"] += 1

    # Report progress every 10 images (adjust if desired)
    if idx == 1 or idx % 10 == 0 or idx == total_imgs:
        pct = (idx / total_imgs) * 100
        print(f"⏳ Progreso: {idx}/{total_imgs} ({pct:.1f}%)")

    img = cv2.imread(str(img_path))
    if img is None:
        stats["unreadable"] += 1
        continue

    h, w = img.shape[:2]

    # ROI in pixels + ROI mask
    roi_poly = polygon_to_pixels(roi_norm, w, h)
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(roi_mask, [roi_poly], 255)

    # ---------- PREDICTION WITH THE BEST CONFIGURATION ----------
    results = model.predict(
        source=img,
        imgsz=IMG_SIZE,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        classes=CLASSES,
        verbose=False
    )[0]

    total_car = 0
    valid_car = 0
    outlier_car = 0

    debug_img = img.copy()

    if results.boxes is not None and len(results.boxes) > 0:
        stats["images_with_car"] += 1

        boxes = results.boxes.xyxy.cpu().numpy().astype(int)
        confs = results.boxes.conf.cpu().numpy()

        for (x1, y1, x2, y2), conf in zip(boxes, confs):
            x1, y1, x2, y2 = clamp_bbox(x1, y1, x2, y2, w, h)
            area = bbox_area(x1, y1, x2, y2)
            if area == 0:
                continue

            total_car += 1
            stats["total_car_dets"] += 1

            # Overlap of bbox vs ROI using a mask
            patch = roi_mask[y1:y2, x1:x2]
            inter = cv2.countNonZero(patch)
            overlap_ratio = inter / area

            if overlap_ratio >= OVERLAP_THRESHOLD:
                outlier_car += 1
                stats["outlier_car_dets"] += 1
                if DRAW_DEBUG:
                    cv2.rectangle(debug_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(debug_img, f"ROI {overlap_ratio:.2f}", (x1, max(15, y1 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            else:
                valid_car += 1
                stats["valid_car_dets"] += 1
                if DRAW_DEBUG:
                    cv2.rectangle(debug_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(debug_img, f"OK {overlap_ratio:.2f}", (x1, max(15, y1 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # Always draw the ROI (debug)
    if DRAW_DEBUG:
        cv2.polylines(debug_img, [roi_poly], True, (255, 0, 0), 2)

    # ---------- BLACKLIST ----------
    # an image is removed if at least one car overlaps the ROI by the defined percentage (20% or more)
    if outlier_car > 0:
        blacklist.append(img_path.name)
        stats["images_blacklisted"] += 1

        if DRAW_DEBUG:
            cv2.imwrite(str(REVIEW_OUT_DIR / img_path.name), debug_img)

   

# ----------------------------------
# SAVE BLACKLIST
# ----------------------------------
with open(BLACKLIST_FILE, "w", encoding="utf-8") as f:
    for name in blacklist:
        f.write(name + "\n")

# ----------------------------------
# SUMMARY
# ----------------------------------
print("\n===== RESUMEN ROI OUTLIERS =====")
print(f"Processed:            {stats['processed']}")
print(f"Unreadable:           {stats['unreadable']}")
print(f"Images with cars:     {stats['images_with_car']}")
print(f"Total car detections: {stats['total_car_dets']}")
print(f"Dets car OUTLIER(ROI): {stats['outlier_car_dets']}")
print(f"Dets car VALIDAS:      {stats['valid_car_dets']}")
print(f"Images in blacklist:  {stats['images_blacklisted']}")

if stats["processed"] - stats["unreadable"] > 0:
    pct_bl = (stats["images_blacklisted"] / (stats["processed"] - stats["unreadable"])) * 100
    print(f"% blacklisted images: {pct_bl:.2f}%")

print(f"\n📄 Blacklist: {BLACKLIST_FILE}")
print(f"🖼️ Outliers marcados: {REVIEW_OUT_DIR}")


# If it is still 0, check the following
if stats["total_car_dets"] == 0:
    print("\n⚠️ WARNING: YOLO did not detect any car.")
    print("   Check that the 'car' class is really 2 in your model (model.names).")
    print("   O prueba subir imgsz=1920 y/o bajar conf a 0.10 temporalmente.")
if stats["images_blacklisted"] == 0 and stats["total_car_dets"] > 0:
    print("\n⚠️ WARNING: cars were detected, but none met the overlap threshold.")
    print("   Try lowering OVERLAP_THRESHOLD to 0.10 to check whether the ROI is well positioned.")
