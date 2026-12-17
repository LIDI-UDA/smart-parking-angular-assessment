import argparse
import cv2
import json
from pathlib import Path
import sys

SRC_ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from path_resolver import WorkspacePaths, resolve_dataset_dir

# ----------------------------------
# PATHS
# ----------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Define the workspace NEGATIVE ROI from dataset_dir")
    p.add_argument("--dataset-dir", type=Path, default=None)
    return p.parse_args()


ARGS = parse_args()
DATASET_DIR = resolve_dataset_dir(ARGS.dataset_dir)
PATHS = WorkspacePaths.from_dataset_dir(DATASET_DIR)
PATHS.ensure_workspace_dirs()

ROI_FILE = PATHS.negative_roi_file


# ----------------------------------
# VISUALIZATION PARAMETERS
# ----------------------------------
MAX_W, MAX_H = 1200, 800

# ----------------------------------
# LOAD THE EMPTY REFERENCE IMAGE OF THE WORKSPACE
# ----------------------------------
try:
    img_path = PATHS.resolve_empty_image()
except FileNotFoundError as exc:
    print(f"❌ {exc}")
    raise SystemExit(1)

img = cv2.imread(str(img_path))
if img is None:
    print(f"❌ Could not read the image: {img_path}")
    raise SystemExit(1)

h, w = img.shape[:2]
print(f"📸 Reference image: {img_path.name} ({w}x{h})")

# ----------------------------------
# SCALING
# ----------------------------------
scale = min(MAX_W / w, MAX_H / h, 1.0)
disp_w, disp_h = int(w * scale), int(h * scale)

def to_display(point_xy):
    x, y = point_xy
    return int(x * scale), int(y * scale)

def to_original(x_disp, y_disp):
    x = int(x_disp / scale)
    y = int(y_disp / scale)
    x = max(0, min(w - 1, x))
    y = max(0, min(h - 1, y))
    return x, y

img_display = cv2.resize(img, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

# ----------------------------------
# VARIABLES
# ----------------------------------
points = []

# ----------------------------------
# REDRAW
# ----------------------------------
def redraw():
    global img_display
    img_display = cv2.resize(img, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

    for p in points:
        pd = to_display(p)
        cv2.circle(img_display, pd, 5, (0, 0, 255), -1)

    for i in range(1, len(points)):
        p1 = to_display(points[i - 1])
        p2 = to_display(points[i])
        cv2.line(img_display, p1, p2, (0, 255, 0), 2)

# ----------------------------------
# MOUSE
# ----------------------------------
def mouse_callback(event, x, y, flags, param):
    global points
    if event == cv2.EVENT_LBUTTONDOWN:
        ox, oy = to_original(x, y)
        points.append((ox, oy))
        redraw()
        cv2.imshow("Definir ROI NEGATIVA", img_display)

# ----------------------------------
# WINDOW
# ----------------------------------
cv2.namedWindow("Definir ROI NEGATIVA", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Definir ROI NEGATIVA", disp_w, disp_h)
cv2.setMouseCallback("Definir ROI NEGATIVA", mouse_callback)

print("\nINSTRUCCIONES:")
print(" - Click izquierdo: agregar punto")
print(" - Tecla 'r': reset points")
print(" - Tecla 'c': confirmar y guardar ROI NEGATIVA")
print(" - Key 'q' or ESC: exit without saving\n")

redraw()

# ----------------------------------
# LOOP
# ----------------------------------
while True:
    cv2.imshow("Definir ROI NEGATIVA", img_display)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("r"):
        points = []
        redraw()
        print("🔄 ROI reiniciada")

    elif key == ord("c"):
        if len(points) < 3:
            print("⚠️ At least 3 points are required for a polygon")
            continue

        redraw()
        p_last = to_display(points[-1])
        p_first = to_display(points[0])
        cv2.line(img_display, p_last, p_first, (0, 255, 0), 2)
        cv2.imshow("Definir ROI NEGATIVA", img_display)
        cv2.waitKey(400)

        roi_normalized = [
            {"x": round(px / w, 6), "y": round(py / h, 6)}
            for (px, py) in points
        ]

        with open(ROI_FILE, "w", encoding="utf-8") as f:
            json.dump(roi_normalized, f, indent=4)

        print(f"\n✅ NEGATIVE ROI saved successfully at:\n{ROI_FILE}")
        break

    elif key == ord("q") or key == 27:
        print("⛔ Exited without saving the ROI")
        break

cv2.destroyAllWindows()
