import argparse
import csv
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2

SRC_ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from path_resolver import WorkspacePaths, first_existing_path, resolve_dataset_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Visualize plate clusters on the empty image"
    )
    p.add_argument("--dataset-dir", type=Path, default=None)
    return p.parse_args()


ARGS = parse_args()
DATASET_DIR = resolve_dataset_dir(ARGS.dataset_dir)
PATHS = WorkspacePaths.from_dataset_dir(DATASET_DIR)
PATHS.ensure_workspace_dirs()

CSV_INPUT = first_existing_path(
    (PATHS.plate_plaza_csv, PATHS.plate_dbscan_csv),
    "CSV de clustering de placas",
)
IMAGE_BASE = PATHS.resolve_empty_image()
OUTPUT_IMG = PATHS.plate_visualization_png

POINT_RADIUS = 3
TEXT_SCALE = 0.7
TEXT_THICKNESS = 2


def build_cluster_colors(cluster_ids: list[int]) -> dict[int, tuple[int, int, int]]:
    rng = random.Random(42)
    colors: dict[int, tuple[int, int, int]] = {}
    for cluster_id in cluster_ids:
        if cluster_id == -1:
            colors[cluster_id] = (180, 180, 180)
            continue

        colors[cluster_id] = (
            rng.randint(50, 255),
            rng.randint(50, 255),
            rng.randint(50, 255),
        )
    return colors


def format_cluster_label(cluster_id: int, plaza_ids: set[int]) -> str:
    if cluster_id == -1:
        return "Noise"

    label = f"C{cluster_id}"
    valid_plazas = sorted(pid for pid in plaza_ids if pid != -1)
    if len(valid_plazas) == 1:
        label += f" P{valid_plazas[0]}"
    return label


def main() -> None:
    img = cv2.imread(str(IMAGE_BASE))
    if img is None:
        raise FileNotFoundError(f"Could not load the image: {IMAGE_BASE}")

    height, width = img.shape[:2]
    print(f"Base image: {IMAGE_BASE}")
    print(f"Base image size: W={width}, H={height}")
    print(f"CSV usado: {CSV_INPUT}")

    min_x = math.inf
    max_x = -math.inf
    min_y = math.inf
    max_y = -math.inf
    total_points = 0
    outside_image = 0

    points: list[tuple[float, float, int, int]] = []
    cluster_stats: dict[int, dict[str, object]] = defaultdict(
        lambda: {"xs": [], "ys": [], "plaza_ids": set()}
    )

    with CSV_INPUT.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []

        for col in ("x_platecen", "y_platecen", "cluster"):
            if col not in fieldnames:
                raise RuntimeError(f"Missing column '{col}' in the CSV.")

        has_plaza_id = "plaza_id" in fieldnames

        for row in reader:
            x = float(row["x_platecen"])
            y = float(row["y_platecen"])
            cluster_id = int(float(row["cluster"]))
            plaza_id = int(float(row["plaza_id"])) if has_plaza_id else -1

            total_points += 1
            min_x = min(min_x, x)
            max_x = max(max_x, x)
            min_y = min(min_y, y)
            max_y = max(max_y, y)

            if x < 0 or x >= width or y < 0 or y >= height:
                outside_image += 1
                continue

            points.append((x, y, cluster_id, plaza_id))
            stats = cluster_stats[cluster_id]
            stats["xs"].append(x)
            stats["ys"].append(y)
            stats["plaza_ids"].add(plaza_id)

    if not points:
        raise RuntimeError("There are no valid points inside the image to draw.")

    print("\nCoordinate range in the CSV:")
    print(f"  x: min={min_x:.2f}, max={max_x:.2f}")
    print(f"  y: min={min_y:.2f}, max={max_y:.2f}")
    print(f"  Total points: {total_points}")
    print(
        f"  Outside the image: {outside_image} "
        f"({(outside_image / total_points * 100 if total_points else 0):.2f}%)"
    )

    cluster_ids = sorted(cluster_stats.keys())
    colors = build_cluster_colors(cluster_ids)

    for x, y, cluster_id, _plaza_id in points:
        cv2.circle(
            img,
            (int(round(x)), int(round(y))),
            POINT_RADIUS,
            colors[cluster_id],
            -1,
        )

    for cluster_id, stats in cluster_stats.items():
        xs = stats["xs"]
        ys = stats["ys"]
        plaza_ids = stats["plaza_ids"]
        cx = int(round(sum(xs) / len(xs)))
        cy = int(round(sum(ys) / len(ys)))
        label = format_cluster_label(cluster_id, plaza_ids)

        cv2.putText(
            img,
            label,
            (cx + 8, cy - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            TEXT_SCALE,
            (0, 0, 0),
            TEXT_THICKNESS + 1,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            label,
            (cx + 8, cy - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            TEXT_SCALE,
            colors[cluster_id],
            TEXT_THICKNESS,
            cv2.LINE_AA,
        )

    OUTPUT_IMG.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUTPUT_IMG), img)

    n_clusters = len([cid for cid in cluster_ids if cid != -1])
    n_noise = sum(1 for _x, _y, cid, _pid in points if cid == -1)

    print(f"\nImage saved: {OUTPUT_IMG}")
    print(f"Clusters detectados: {n_clusters}")
    print(f"Noise points (-1): {n_noise}")


if __name__ == "__main__":
    main()
