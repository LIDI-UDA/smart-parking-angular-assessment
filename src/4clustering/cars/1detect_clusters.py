import argparse
import cv2
import pandas as pd
import random
import numpy as np
from pathlib import Path
import sys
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


# ----------------------------------
# PATHS
# ----------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Apply DBSCAN to the detected vehicles")
    p.add_argument("--dataset-dir", type=Path, default=None)
    return p.parse_args()


ARGS = parse_args()
DATASET_DIR = resolve_dataset_dir(ARGS.dataset_dir)
PATHS = WorkspacePaths.from_dataset_dir(DATASET_DIR)
PATHS.ensure_workspace_dirs()

CSV_INPUT = PATHS.centroids_bbox_roi_csv
IMAGE_BASE = PATHS.resolve_empty_image()

CSV_OUT = PATHS.car_clusters_filtered_csv
OUTPUT_IMAGE = PATHS.car_clusters_filtered_png


# ----------------------------------
# DBSCAN PARAMETERS (ELLIPTICAL METRIC)
# ----------------------------------
CONFIG, CONFIG_SOURCES = load_pipeline_config(PATHS)
print(describe_config_sources(PATHS, CONFIG_SOURCES))

cars_cfg = require_config_section(
    CONFIG,
    ("clustering", "cars", "dbscan"),
    "clustering.cars.dbscan",
)

scale_x = float(cars_cfg["scale_x"])
scale_y = float(cars_cfg["scale_y"])
eps = float(cars_cfg["eps"])
min_samples = int(cars_cfg["min_samples"])
outlier_std_factor = float(cars_cfg.get("outlier_std_factor", 2.0))

print(
    "Parametros DBSCAN carros: "
    f"scale_x={scale_x}, scale_y={scale_y}, eps={eps}, "
    f"min_samples={min_samples}, outlier_std_factor={outlier_std_factor}"
)


# ----------------------------------
# LOAD DATA
# ----------------------------------
df = pd.read_csv(CSV_INPUT)

required_cols = {"x_cen", "y_cen"}
missing = required_cols - set(df.columns)
if missing:
    raise ValueError(f"Missing columns in the CSV: {missing}")

img = cv2.imread(str(IMAGE_BASE))
if img is None:
    raise FileNotFoundError("Could not load the base image")


# ----------------------------------
# DBSCAN WITH SCALING (ELLIPTICAL DISTANCE)
# ----------------------------------
X = df[["x_cen", "y_cen"]].astype(float).values

X_scaled = X.copy()
X_scaled[:, 0] = X_scaled[:, 0] / scale_x
X_scaled[:, 1] = X_scaled[:, 1] / scale_y

db = DBSCAN(eps=eps, min_samples=min_samples)
labels = db.fit_predict(X_scaled)

df["cluster"] = labels


# ----------------------------------
# INTRA-CLUSTER OUTLIER FILTERING
# ----------------------------------
df_filtered = df.copy()

total_outliers_removed = 0

for cluster_id in df["cluster"].unique():

    if cluster_id == -1:
        continue  # do not modify DBSCAN noise

    cluster_mask = df["cluster"] == cluster_id
    cluster_points = df[cluster_mask]

    if len(cluster_points) < 5:
        continue  # avoid statistical problems in small clusters

    # Centroid
    cx = cluster_points["x_cen"].mean()
    cy = cluster_points["y_cen"].mean()

    # Euclidean distances to the centroid
    distances = np.sqrt(
        (cluster_points["x_cen"] - cx) ** 2 +
        (cluster_points["y_cen"] - cy) ** 2
    )

    mean_dist = distances.mean()
    std_dist = distances.std()

    threshold = mean_dist + outlier_std_factor * std_dist

    # Detect outliers
    outlier_mask = distances > threshold
    outliers_index = cluster_points[outlier_mask].index

    total_outliers_removed += len(outliers_index)

    # Remove from the filtered dataframe
    df_filtered = df_filtered.drop(outliers_index)

print("Listo")
print(f"Clusters detected (without noise): {len(set(labels)) - (1 if -1 in labels else 0)}")
print(f"DBSCAN noise points (-1): {(labels == -1).sum()}")
print(f"Outliers eliminados intra-cluster: {total_outliers_removed}")
print(f"Final points after filtering: {len(df_filtered)}")


# ----------------------------------
# SAVE FILTERED CSV
# ----------------------------------
df_filtered.to_csv(CSV_OUT, index=False)
print(f"CSV saved at: {CSV_OUT}")


# ----------------------------------
# COLORS PER CLUSTER
# ----------------------------------
random.seed(42)
cluster_colors = {}

def get_color(cluster_id):
    if cluster_id not in cluster_colors:
        cluster_colors[cluster_id] = (
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(0, 255),
        )
    return cluster_colors[cluster_id]


# ----------------------------------
# DRAW POINTS (USING FILTERED DATA)
# ----------------------------------
for _, row in df_filtered.iterrows():
    x = int(float(row["x_cen"]))
    y = int(float(row["y_cen"]))
    cluster = int(row["cluster"])

    if cluster == -1:
        color = (255, 255, 0)  # DBSCAN noise
        radius = 3
    else:
        color = get_color(cluster)
        radius = 3

    cv2.circle(img, (x, y), radius, color, -1)


# ----------------------------------
# DRAW THE CLUSTER LABEL
# ----------------------------------
for cluster_id in sorted(df_filtered["cluster"].unique()):

    if cluster_id == -1:
        continue

    cluster_points = df_filtered[df_filtered["cluster"] == cluster_id]

    cx = int(cluster_points["x_cen"].mean())
    cy = int(cluster_points["y_cen"].mean())

    cv2.putText(
        img,
        f"C{cluster_id}",
        (cx - 10, cy - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        2
    )


# ----------------------------------
# SAVE FINAL IMAGE
# ----------------------------------
cv2.imwrite(str(OUTPUT_IMAGE), img)
print(f"Image generated: {OUTPUT_IMAGE}")
