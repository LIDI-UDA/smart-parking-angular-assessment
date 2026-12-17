import argparse
import pandas as pd
from pathlib import Path
import sys

SRC_ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from path_resolver import WorkspacePaths, resolve_dataset_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Assign plaza_id (slot identifier) by ordering clusters by X")
    p.add_argument("--dataset-dir", type=Path, default=None)
    return p.parse_args()


ARGS = parse_args()
DATASET_DIR = resolve_dataset_dir(ARGS.dataset_dir)
PATHS = WorkspacePaths.from_dataset_dir(DATASET_DIR)
PATHS.ensure_workspace_dirs()

csv_path = PATHS.car_clusters_without_noise_csv
df = pd.read_csv(csv_path)


df = df.rename(columns={"y2,": "y2"})

def assign_plaza_id_by_x(df, cluster_col="cluster", x_col="x_cen", y_col="y_cen",
                         plaza_col="plaza_id", start_id=1):
    # centroid per cluster
    centroids = (
        df.groupby(cluster_col)[[x_col, y_col]]
        .mean()
        .rename(columns={x_col: "cx", y_col: "cy"})
        .reset_index()
    )

    # order clusters from left to right
    centroids = centroids.sort_values("cx").reset_index(drop=True)

    # mapping cluster -> plaza_id
    centroids[plaza_col] = range(start_id, start_id + len(centroids))
    mapping = dict(zip(centroids[cluster_col], centroids[plaza_col]))

    # assign plaza_id (slot identifier) to each dataframe row
    df[plaza_col] = df[cluster_col].map(mapping)

    return df, centroids, mapping

df2, centroids, mapping = assign_plaza_id_by_x(df)

print("Mapping cluster -> plaza_id:", mapping)
print("\nCentroides ordenados:\n", centroids)

df2.to_csv(PATHS.car_clusters_with_plaza_csv, index=False)
