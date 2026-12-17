import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.spatial import ConvexHull
from shapely.geometry import Polygon
import pickle
import sys

SRC_ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from path_resolver import WorkspacePaths, resolve_dataset_dir

def main():

    # =====================================
    # 1. PATHS ACCORDING TO THE ACTUAL STRUCTURE
    # =====================================
    parser = argparse.ArgumentParser(description="Generate the convex hull per slot")
    parser.add_argument("--dataset-dir", type=Path, default=None)
    args = parser.parse_args()

    dataset_dir = resolve_dataset_dir(args.dataset_dir)
    paths = WorkspacePaths.from_dataset_dir(dataset_dir)
    paths.ensure_workspace_dirs()

    csv_path = paths.car_clusters_with_plaza_csv
    output_path = paths.hulls_pkl

    print(f"Reading CSV from: {csv_path}")

    # =====================================
    # 2. LOAD DATA
    # =====================================

    df = pd.read_csv(csv_path)

    # =====================================
    # 3. GENERATE THE CONVEX HULL PER SLOT
    # =====================================

    zonas = {}

    for plaza_id, g in df.groupby("plaza_id"):

        pts = g[["x_cen", "y_cen"]].to_numpy()

        if len(pts) < 3:
            print(f"Slot {plaza_id} skipped (fewer than 3 points)")
            continue

        # --- Convex Hull ---
        hull = ConvexHull(pts)
        hull_pts = pts[hull.vertices]

        raw_poly = Polygon(hull_pts)

        # --- Adaptive buffer (flexibility) ---
        centroide = pts.mean(axis=0)
        distancias = np.sqrt(((pts - centroide)**2).sum(axis=1))
        buffer_px = 1.5 * np.std(distancias)

        poly_buffer = raw_poly.buffer(buffer_px)

        zonas[plaza_id] = {
            "raw_polygon": raw_poly,
            "polygon": poly_buffer,
            "centroid": centroide,
            "buffer_px": buffer_px
        }

        print(f"Slot {plaza_id} processed | Buffer: {buffer_px:.2f}")

    # =====================================
    # 4. SAVE RESULT
    # =====================================

    with open(output_path, "wb") as f:
        pickle.dump(zonas, f)

    print(f"\nZones saved successfully at: {output_path}")
    print("Proceso terminado ✅")


if __name__ == "__main__":
    main()
