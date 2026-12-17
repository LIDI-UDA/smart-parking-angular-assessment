import argparse
import colorsys
import csv
from pathlib import Path
import pickle
import cv2
import numpy as np
import sys

SRC_ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from path_resolver import WorkspacePaths, resolve_dataset_dir


RAW_HULL_COLOR = (255, 0, 0)      # Blue: original convex hull
BUFFER_HULL_COLOR = (0, 255, 0)   # Green: adaptive buffer
LABEL_COLOR = (0, 0, 255)         # Red: slot label
POINT_RADIUS = 3


def build_cluster_colors(cluster_ids):
    colors = {}
    ordered_ids = sorted(cluster_ids)
    n_clusters = len(ordered_ids)

    for index, cluster_id in enumerate(ordered_ids):
        hue = index / max(n_clusters, 1)
        red, green, blue = colorsys.hsv_to_rgb(hue, 0.82, 1.0)
        color = (
            int(round(blue * 255)),
            int(round(green * 255)),
            int(round(red * 255)),
        )

        # Avoid exact duplicates when there are many clusters and the rounding coincides.
        while color in colors.values():
            hue = (hue + 0.037) % 1.0
            red, green, blue = colorsys.hsv_to_rgb(hue, 0.82, 1.0)
            color = (
                int(round(blue * 255)),
                int(round(green * 255)),
                int(round(red * 255)),
            )

        colors[cluster_id] = color

    return colors


def polygon_to_cv_points(poly):
    if poly is None or poly.is_empty:
        return None

    coords = np.array(poly.exterior.coords)
    pts = coords.astype(np.int32)
    return pts.reshape((-1, 1, 2))


def draw_polygon(image, poly, color, thickness):
    pts = polygon_to_cv_points(poly)
    if pts is None:
        return

    cv2.polylines(
        image,
        [pts],
        isClosed=True,
        color=color,
        thickness=thickness,
        lineType=cv2.LINE_AA,
    )


def draw_legend(image):
    x, y = 20, 30
    items = [
        ("Convex hull normal", RAW_HULL_COLOR),
        ("Buffer adaptativo", BUFFER_HULL_COLOR),
    ]

    for i, (text, color) in enumerate(items):
        yy = y + i * 28
        cv2.line(image, (x, yy), (x + 40, yy), color, 3, cv2.LINE_AA)
        cv2.putText(
            image,
            text,
            (x + 50, yy + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )


def draw_cluster_centroids(image, csv_path):
    print(f"Reading centroids without outliers: {csv_path}")

    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
        required = {"x_cen", "y_cen", "cluster", "plaza_id"}
        missing = required - fieldnames
        if missing:
            raise RuntimeError(f"Missing columns in {csv_path}: {sorted(missing)}")

        points = []
        skipped_noise = 0

        for row in reader:
            cluster_id = int(float(row["cluster"]))
            plaza_id = int(float(row["plaza_id"]))

            if cluster_id == -1 or plaza_id == -1:
                skipped_noise += 1
                continue

            x = int(round(float(row["x_cen"])))
            y = int(round(float(row["y_cen"])))
            points.append((x, y, cluster_id))

    cluster_ids = {cluster_id for _x, _y, cluster_id in points}
    cluster_colors = build_cluster_colors(cluster_ids)

    for x, y, cluster_id in points:
        cv2.circle(image, (x, y), POINT_RADIUS, cluster_colors[cluster_id], -1)

    print(f"Clusters dibujados: {len(cluster_ids)}")
    print(f"Centroides dibujados: {len(points)}")
    print(f"Centroides outlier omitidos: {skipped_noise}")


def main():

    # =====================================
    # 1. PATHS ACCORDING TO THE STRUCTURE
    # =====================================

    parser = argparse.ArgumentParser(description="Visualize the workspace convex hulls")
    parser.add_argument("--dataset-dir", type=Path, default=None)
    args = parser.parse_args()

    dataset_dir = resolve_dataset_dir(args.dataset_dir)
    paths = WorkspacePaths.from_dataset_dir(dataset_dir)
    paths.ensure_workspace_dirs()

    image_path = paths.resolve_empty_image()
    centroids_path = paths.car_clusters_with_plaza_csv
    zonas_path = paths.resolve_hulls_pkl()
    output_path = paths.convex_overlay_png

    print(f"Reading image: {image_path}")
    print(f"Reading centroids: {centroids_path}")
    print(f"Reading zones: {zonas_path}")

    # =====================================
    # 2. LOAD DATA
    # =====================================

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError("Could not load the image.")

    with open(zonas_path, "rb") as f:
        zonas = pickle.load(f)

    draw_cluster_centroids(image, centroids_path)

    # =====================================
    # 3. DRAW HULLS
    # =====================================

    for plaza_id, data in zonas.items():

        raw_poly = data.get("raw_polygon")
        buffer_poly = data.get("polygon")

        # Draw the original hull and then the adaptive buffer for comparison.
        draw_polygon(image, raw_poly, RAW_HULL_COLOR, 2)

        draw_polygon(image, buffer_poly, BUFFER_HULL_COLOR, 3)

        # Write the slot label
        centroid = data["centroid"]
        cx, cy = int(centroid[0]), int(centroid[1])

        cv2.putText(
            image,
            f"P{plaza_id}",
            (cx, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            LABEL_COLOR,
            2,
            cv2.LINE_AA,
        )

    # =====================================
    # 4. SAVE RESULT
    # =====================================

    draw_legend(image)

    cv2.imwrite(str(output_path), image)

    print(f"\nImage saved at: {output_path}")
    print("Visualizacion completada OK")


if __name__ == "__main__":
    main()
