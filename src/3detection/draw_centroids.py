import argparse
import cv2
import csv
import random
from pathlib import Path
import sys

SRC_ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from path_resolver import WorkspacePaths, resolve_dataset_dir

# PATHS
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Draw the detected centroids on the empty image")
    p.add_argument("--dataset-dir", type=Path, default=None)
    return p.parse_args()


ARGS = parse_args()
DATASET_DIR = resolve_dataset_dir(ARGS.dataset_dir)
PATHS = WorkspacePaths.from_dataset_dir(DATASET_DIR)
PATHS.ensure_workspace_dirs()

CSV_DIR = PATHS.centroids_bbox_roi_csv
IMAGE_BASE = PATHS.resolve_empty_image()
OUTPUT_IMAGE = PATHS.centroids_bbox_roi_map_png

# LOAD BASE IMAGE
img = cv2.imread(str(IMAGE_BASE))
if img is None:
    raise FileNotFoundError(f"Could not load the image: {IMAGE_BASE}")


# COLORS PER CLUSTER
cluster_colors = {}

def get_color(cluster_id):
    if cluster_id not in cluster_colors:
        cluster_colors[cluster_id] = (
            random.randint(0,255),
            random.randint(0,255),
            random.randint(0,255)
        )
    return cluster_colors[cluster_id]

# READ THE CSV AND DRAW THE POINTS
with CSV_DIR.open(newline='') as f:
    reader = csv.DictReader(f)
    for row in reader:
        x = int(float(row["x_cen"]))
        y = int(float(row["y_cen"]))
        cluster = int(float(row["cluster"]))

        if cluster == -1:
            color = (0,0,255) 
            radius = 3
        else:
            color = get_color(cluster)
            radius = 3
        
        cv2.circle(img, (x,y), radius, color, -1)

# SAVE RESULT
cv2.imwrite(str(OUTPUT_IMAGE),img)
print(f"Image saved successfully at {OUTPUT_IMAGE}")
