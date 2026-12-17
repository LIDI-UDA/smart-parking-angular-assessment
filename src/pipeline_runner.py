from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from path_resolver import DATASET_DIR_ENV, WorkspacePaths, resolve_dataset_dir


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class MenuAction:
    key: str
    title: str
    description: str
    requirement_check: Callable[[WorkspacePaths], list[str]]
    runner: Callable[[WorkspacePaths], bool]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interactive pipeline runner")
    p.add_argument("--dataset-dir", type=Path, default=None)
    return p.parse_args()


def ask_dataset_dir() -> Path:
    try:
        return resolve_dataset_dir(None)
    except ValueError:
        pass

    raw = input("Enter the path of dataset_dir: ").strip()
    if not raw:
        raise ValueError("No dataset path was entered.")
    return resolve_dataset_dir(raw)


def resolve_paths_from_args(args: argparse.Namespace) -> WorkspacePaths:
    dataset_dir = resolve_dataset_dir(args.dataset_dir) if args.dataset_dir else ask_dataset_dir()
    paths = WorkspacePaths.from_dataset_dir(dataset_dir)
    paths.ensure_workspace_dirs()
    return paths


def roi_exists(paths: WorkspacePaths) -> bool:
    return any(path.exists() for path in paths.roi_candidates)


def negative_roi_exists(paths: WorkspacePaths) -> bool:
    return any(path.exists() for path in paths.negative_roi_candidates)


def empty_image_exists(paths: WorkspacePaths) -> bool:
    return any(path.exists() for path in paths.empty_image_candidates)


def hulls_exist(paths: WorkspacePaths) -> bool:
    return any(path.exists() for path in paths.hulls_pkl_candidates)


def car_clustering_ready(paths: WorkspacePaths) -> bool:
    return paths.car_clusters_with_plaza_csv.exists()


def plate_clustering_ready(paths: WorkspacePaths) -> bool:
    return paths.plate_plaza_csv.exists()


def pca_ready(paths: WorkspacePaths) -> bool:
    return paths.pca_csv.exists()


def mad_ready(paths: WorkspacePaths) -> bool:
    return paths.mad_csv.exists()


def run_script(script_relative_path: str, paths: WorkspacePaths, extra_args: list[str] | None = None) -> bool:
    script_path = PROJECT_ROOT / script_relative_path
    if not script_path.exists():
        print(f"\n[ERROR] The script does not exist: {script_path}")
        return False

    cmd = [sys.executable, str(script_path), "--dataset-dir", str(paths.dataset_dir)]
    if extra_args:
        cmd.extend(extra_args)

    env = os.environ.copy()
    env[DATASET_DIR_ENV] = str(paths.dataset_dir)

    print(f"\n[RUN] {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env)
    if result.returncode != 0:
        print(f"[ERROR] The script failed with exit code {result.returncode}: {script_path.name}")
        return False
    return True


def run_sequence(title: str, paths: WorkspacePaths, script_paths: list[str]) -> bool:
    print(f"\n=== Running: {title} ===")
    for script_path in script_paths:
        if not run_script(script_path, paths):
            print(f"[STOP] The sequence was stopped: {title}")
            return False
    print(f"[OK] Secuencia completada: {title}")
    return True


def no_requirements(_paths: WorkspacePaths) -> list[str]:
    return []


def require_roi(paths: WorkspacePaths) -> list[str]:
    missing: list[str] = []
    if not roi_exists(paths):
        missing.append(
            "The main ROI is missing from the workspace. First create "
            f"{paths.roi_file.name} inside {paths.rois_dir}."
        )
    return missing


def require_negative_roi(paths: WorkspacePaths) -> list[str]:
    missing: list[str] = []
    if not negative_roi_exists(paths):
        missing.append(
            "The negative ROI is missing. First create "
            f"{paths.negative_roi_file.name} inside {paths.rois_dir}."
        )
    return missing


def require_car_clustering_inputs(paths: WorkspacePaths) -> list[str]:
    missing = require_roi(paths)
    if not empty_image_exists(paths):
        missing.append(
            "The empty base image is missing in data/. A file such as "
            "'*VACIA*.*' or 'empty_scene.jpg' is expected."
        )
    return missing


def require_plate_clustering_prereqs(paths: WorkspacePaths) -> list[str]:
    missing: list[str] = []
    if not car_clustering_ready(paths):
        missing.append(
            "Vehicle clustering must be completed before running plate clustering. "
            f"Missing {paths.car_clusters_with_plaza_csv.name} in {paths.clustering_cars_dir}."
        )
    return missing


def require_convex_hull_prereqs(paths: WorkspacePaths) -> list[str]:
    missing: list[str] = []
    if not car_clustering_ready(paths):
        missing.append(
            "The convex hull cannot be generated without complete vehicle clustering. "
            f"Missing {paths.car_clusters_with_plaza_csv.name}."
        )
    return missing


def require_pca_prereqs(paths: WorkspacePaths) -> list[str]:
    missing: list[str] = []
    if not car_clustering_ready(paths):
        missing.append(f"Missing {paths.car_clusters_with_plaza_csv}.")
    if not plate_clustering_ready(paths):
        missing.append(f"Missing {paths.plate_plaza_csv}.")
    if not hulls_exist(paths):
        missing.append(f"Missing {paths.hulls_pkl} or a compatible variant.")
    return missing


def require_mad_prereqs(paths: WorkspacePaths) -> list[str]:
    missing: list[str] = []
    if not pca_ready(paths):
        missing.append(f"Missing {paths.pca_csv}.")
    return missing


def require_real_time_prereqs(paths: WorkspacePaths) -> list[str]:
    missing = require_roi(paths)
    if not car_clustering_ready(paths):
        missing.append(f"Missing {paths.car_clusters_with_plaza_csv}.")
    if not plate_clustering_ready(paths):
        missing.append(f"Missing {paths.plate_plaza_csv}.")
    if not hulls_exist(paths):
        missing.append(f"Missing {paths.hulls_pkl} or a compatible variant.")
    if not mad_ready(paths):
        missing.append(f"Missing {paths.mad_csv}.")
    return missing


def print_workspace_status(paths: WorkspacePaths) -> None:
    checks = [
        ("Main ROI", roi_exists(paths), paths.rois_dir),
        ("Negative ROI", negative_roi_exists(paths), paths.rois_dir),
        ("Empty base image", empty_image_exists(paths), paths.data_dir),
        ("ROI centroids", paths.centroids_bbox_roi_csv.exists(), paths.centroids_bbox_roi_csv),
        ("Vehicle clustering", car_clustering_ready(paths), paths.car_clusters_with_plaza_csv),
        ("Plate centroids", paths.plate_centroids_csv.exists(), paths.plate_centroids_csv),
        ("Plate clustering", plate_clustering_ready(paths), paths.plate_plaza_csv),
        ("Convex Hull", hulls_exist(paths), paths.artifacts_dir),
        ("PCA", pca_ready(paths), paths.pca_csv),
        ("MAD", mad_ready(paths), paths.mad_csv),
    ]

    print("\n=== Workspace status ===")
    print(f"Workspace : {paths.workspace_root}")
    print(f"Dataset   : {paths.dataset_dir}")
    print("")
    for label, ok, detail in checks:
        flag = "OK" if ok else "MISSING"
        print(f"[{flag:5}] {label:<18} -> {detail}")


def show_blocking_warnings(title: str, missing: list[str]) -> None:
    print(f"\n[WARNING] '{title}' is not executed because prerequisites are missing:")
    for item in missing:
        print(f" - {item}")


def run_define_roi(paths: WorkspacePaths) -> bool:
    return run_script("src/1def_roi/def_ROI.py", paths)


def run_define_negative_roi(paths: WorkspacePaths) -> bool:
    return run_script("src/1def_roi/def_negativeROI.py", paths)


def run_status(paths: WorkspacePaths) -> bool:
    print_workspace_status(paths)
    return True


def run_detect_outliers(paths: WorkspacePaths) -> bool:
    return run_sequence(
        "Negative-ROI cleaning",
        paths,
        [
            "src/2clear_dataset/detect_outliers.py",
            "src/2clear_dataset/delet_outliers.py",
        ],
    )


def run_car_clustering(paths: WorkspacePaths) -> bool:
    return run_sequence(
        "Vehicle clustering",
        paths,
        [
            "src/3detection/get_centroids_ROI.py",
            "src/4clustering/cars/1detect_clusters.py",
            "src/4clustering/cars/2del_noise.py",
            "src/4clustering/cars/3order_by_plazaID.py",
        ],
    )


def run_plate_clustering(paths: WorkspacePaths) -> bool:
    return run_sequence(
        "Plate clustering",
        paths,
        [
            "src/3detection/detect_plates.py",
            "src/4clustering/plates/1apply_DBSCAN_plates.py",
            "src/4clustering/plates/draw_plateClusters.py",
            "src/4clustering/plates/2asignar_plazaID.py",
            "src/4clustering/plates/view_platesClustering.py",
        ],
    )


def run_convex_hull(paths: WorkspacePaths) -> bool:
    return run_script("src/5convexhull/convexhull.py", paths)


def run_pca(paths: WorkspacePaths) -> bool:
    return run_script("src/6pca/PCA_plateCentroids_bboxes.py", paths)


def run_mad(paths: WorkspacePaths) -> bool:
    return run_script("src/7mad/mad.py", paths)


def run_full_offline(paths: WorkspacePaths) -> bool:
    return (
        run_car_clustering(paths)
        and run_plate_clustering(paths)
        and run_convex_hull(paths)
        and run_pca(paths)
        and run_mad(paths)
    )


def run_real_time(paths: WorkspacePaths) -> bool:
    return run_script("src/test_real_time.py", paths)


def pause() -> None:
    input("\nPress ENTER to return to the menu...")


def build_menu() -> list[MenuAction]:
    return [
        MenuAction("1", "Show workspace status", "Shows the available and missing artifacts.", no_requirements, run_status),
        MenuAction("2", "Define main ROI", "Creates the ROI of the current workspace.", no_requirements, run_define_roi),
        MenuAction("3", "Define negative ROI", "Creates the negative ROI of the current workspace.", no_requirements, run_define_negative_roi),
        MenuAction("4", "Negative-ROI cleaning", "Generates the blacklist and moves the outliers.", require_negative_roi, run_detect_outliers),
        MenuAction("5", "Vehicle clustering", "Detects vehicles and assigns plaza_id (slot identifier) by clustering.", require_car_clustering_inputs, run_car_clustering),
        MenuAction("6", "Plate clustering", "Detects plates and assigns plaza_id (slot identifier) by clustering.", require_plate_clustering_prereqs, run_plate_clustering),
        MenuAction("7", "Convex Hull", "Generates a hull per slot from the vehicle clustering.", require_convex_hull_prereqs, run_convex_hull),
        MenuAction("8", "PCA", "Computes the PCA per slot using vehicles and plates.", require_pca_prereqs, run_pca),
        MenuAction("9", "MAD", "Computes the MAD thresholds from the PCA.", require_mad_prereqs, run_mad),
        MenuAction("10", "Complete offline pipeline", "Runs vehicles -> plates -> hull -> PCA -> MAD.", require_car_clustering_inputs, run_full_offline),
        MenuAction("11", "Real-time test", "Opens the real-time evaluation flow.", require_real_time_prereqs, run_real_time),
    ]


def print_menu(paths: WorkspacePaths, actions: list[MenuAction]) -> None:
    print("\n=== Pipeline Runner ===")
    print(f"Workspace: {paths.workspace_root}")
    print(f"Dataset  : {paths.dataset_dir}")
    print("")
    for action in actions:
        print(f"{action.key}. {action.title}")
        print(f"   {action.description}")
    print("0. Exit")


def main() -> None:
    args = parse_args()
    paths = resolve_paths_from_args(args)
    actions = build_menu()
    action_map = {action.key: action for action in actions}

    while True:
        print_menu(paths, actions)
        choice = input("\nSelect an option: ").strip()

        if choice == "0":
            print("Leaving the runner.")
            return

        action = action_map.get(choice)
        if action is None:
            print("\n[WARNING] Invalid option.")
            pause()
            continue

        missing = action.requirement_check(paths)
        if missing:
            show_blocking_warnings(action.title, missing)
            pause()
            continue

        ok = action.runner(paths)
        if ok:
            print(f"\n[OK] Finalizo: {action.title}")
        else:
            print(f"\n[ERROR] Not completed: {action.title}")
        pause()


if __name__ == "__main__":
    main()
