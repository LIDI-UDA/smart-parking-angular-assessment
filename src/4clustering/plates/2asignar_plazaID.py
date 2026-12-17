import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

SRC_ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from path_resolver import WorkspacePaths, resolve_dataset_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Assign plaza_id (slot identifier) to plate clusters")
    p.add_argument("--dataset-dir", type=Path, default=None)
    return p.parse_args()


ARGS = parse_args()
DATASET_DIR = resolve_dataset_dir(ARGS.dataset_dir)
PATHS = WorkspacePaths.from_dataset_dir(DATASET_DIR)
PATHS.ensure_workspace_dirs()

CSV_INPUT = PATHS.plate_dbscan_csv
CSV_OUTPUT = PATHS.plate_plaza_csv
CSV_VEH_REF = PATHS.car_clusters_with_plaza_csv

IGNORE_NOISE = True


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def load_vehicle_plazas_by_x(csv_path: Path) -> list[tuple[int, float]]:
    if not csv_path.exists():
        return []

    plaza_xs: dict[int, list[float]] = defaultdict(list)
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        if "plaza_id" not in fieldnames or "x_cen" not in fieldnames:
            raise RuntimeError(
                f"The vehicle CSV {csv_path} does not contain 'plaza_id' and 'x_cen'."
            )

        for row in reader:
            plaza_id = int(float(row["plaza_id"]))
            if plaza_id == -1:
                continue
            plaza_xs[plaza_id].append(float(row["x_cen"]))

    return sorted(
        [(plaza_id, mean(xs)) for plaza_id, xs in plaza_xs.items()],
        key=lambda item: item[1],
    )


def load_plate_rows_and_clusters(
    csv_path: Path,
) -> tuple[list[dict[str, str]], list[str], list[tuple[int, float]]]:
    rows: list[dict[str, str]] = []
    cluster_xs: dict[int, list[float]] = defaultdict(list)

    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        if not fieldnames:
            raise RuntimeError("CSV vacio.")

        if "plaza_id" not in fieldnames:
            fieldnames.append("plaza_id")

        for row in reader:
            rows.append(row)

            cluster_id = int(float(row["cluster"]))
            if IGNORE_NOISE and cluster_id == -1:
                continue

            x = float(row["x_platecen"])
            cluster_xs[cluster_id].append(x)

    clusters_sorted = sorted(
        [(cluster_id, mean(xs)) for cluster_id, xs in cluster_xs.items()],
        key=lambda item: item[1],
    )
    if not clusters_sorted:
        raise RuntimeError("There are no valid clusters to assign plaza_id.")

    return rows, fieldnames, clusters_sorted


def build_cluster_to_plaza_mapping(
    plate_clusters_sorted: list[tuple[int, float]],
    vehicle_plazas_sorted: list[tuple[int, float]],
) -> dict[int, int]:
    if vehicle_plazas_sorted:
        if len(plate_clusters_sorted) != len(vehicle_plazas_sorted):
            raise RuntimeError(
                "The number of plate clusters does not match the number of vehicle slots.\n"
                f"Plate clusters: {len(plate_clusters_sorted)} -> {[cid for cid, _ in plate_clusters_sorted]}\n"
                f"Vehicle slots: {len(vehicle_plazas_sorted)} -> {[pid for pid, _ in vehicle_plazas_sorted]}\n"
                "A fixed offset will not be applied because it would shift the assignments."
            )

        return {
            cluster_id: plaza_id
            for (cluster_id, _x_plate), (plaza_id, _x_veh) in zip(
                plate_clusters_sorted, vehicle_plazas_sorted
            )
        }

    return {
        cluster_id: plaza_id
        for plaza_id, (cluster_id, _x_plate) in enumerate(plate_clusters_sorted, start=1)
    }


def main() -> None:
    rows, fieldnames, plate_clusters_sorted = load_plate_rows_and_clusters(CSV_INPUT)
    vehicle_plazas_sorted = load_vehicle_plazas_by_x(CSV_VEH_REF)
    cluster_to_plaza = build_cluster_to_plaza_mapping(
        plate_clusters_sorted, vehicle_plazas_sorted
    )

    if vehicle_plazas_sorted:
        print("Using vehicle slots as the spatial reference:")
        for plaza_id, xmean in vehicle_plazas_sorted:
            print(f"  plaza {plaza_id} (xmean veh={xmean:.1f})")
    else:
        print(
            "The vehicle CSV with plaza_id was not found. "
            "plaza_id will be assigned from 1 following the X order."
        )

    print("Mapping cluster -> plaza_id (ordered by X):")
    for cluster_id, xmean in plate_clusters_sorted:
        print(
            f"  cluster {cluster_id} (xmean plate={xmean:.1f}) -> plaza {cluster_to_plaza[cluster_id]}"
        )

    for row in rows:
        cluster_id = int(float(row["cluster"]))
        if IGNORE_NOISE and cluster_id == -1:
            row["plaza_id"] = "-1"
        else:
            row["plaza_id"] = str(cluster_to_plaza.get(cluster_id, -1))

    with CSV_OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nNew CSV with plaza_id generated: {CSV_OUTPUT}")


if __name__ == "__main__":
    main()
