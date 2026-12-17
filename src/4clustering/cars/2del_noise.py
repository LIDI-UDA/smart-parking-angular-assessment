import argparse
import pandas as pd
from pathlib import Path
import sys

SRC_ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from path_resolver import WorkspacePaths, resolve_dataset_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Remove noise points from the vehicle clustering")
    p.add_argument("--dataset-dir", type=Path, default=None)
    return p.parse_args()


ARGS = parse_args()
DATASET_DIR = resolve_dataset_dir(ARGS.dataset_dir)
PATHS = WorkspacePaths.from_dataset_dir(DATASET_DIR)
PATHS.ensure_workspace_dirs()

# load the CSV
df = pd.read_csv(PATHS.car_clusters_filtered_csv)

# check columns
print(df.columns)

# remove noise points (those with cluster -1)
df_sin_ruido = df[df["cluster"]!=-1]

# save the new clean CSV
df_sin_ruido.to_csv(PATHS.car_clusters_without_noise_csv, index=False)

print("noise removed, file saved")
