from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
DATASET_DIR_ENV = "PIPELINE_DATASET_DIR"


def resolve_dataset_dir(dataset_dir: str | Path | None = None) -> Path:
    if dataset_dir is None:
        env_value = os.environ.get(DATASET_DIR_ENV)
        if not env_value:
            raise ValueError(
                "You must provide --dataset-dir or define the environment variable "
                f"{DATASET_DIR_ENV}."
            )
        dataset_dir = env_value

    dataset_path = Path(dataset_dir).resolve()
    if not dataset_path.exists():
        raise FileNotFoundError(f"dataset_dir does not exist: {dataset_path}")
    if not dataset_path.is_dir():
        raise NotADirectoryError(f"dataset_dir is not a folder: {dataset_path}")
    return dataset_path


def first_existing_path(candidates: Iterable[Path], label: str) -> Path:
    checked: list[Path] = []
    for path in candidates:
        checked.append(path)
        if path.exists():
            return path

    checked_lines = "\n".join(f"  - {path}" for path in checked)
    raise FileNotFoundError(f"{label} not found. Tried:\n{checked_lines}")


@dataclass
class WorkspacePaths:
    dataset_dir: Path
    workspace_root: Path
    workspace_name: str

    config_dir: Path
    data_dir: Path
    rois_dir: Path
    results_detection_dir: Path
    clustering_cars_dir: Path
    clustering_plates_dir: Path
    artifacts_dir: Path
    pca_dir: Path
    mad_dir: Path
    convex_hull_dir: Path

    @classmethod
    def from_dataset_dir(cls, dataset_dir: str | Path) -> "WorkspacePaths":
        dataset_path = resolve_dataset_dir(dataset_dir)

        workspace_root = next(
            (p for p in [dataset_path, *dataset_path.parents] if p.parent.name == "workspaces"),
            None,
        )
        if workspace_root is None:
            raise ValueError(f"The path is not inside workspaces/<cam>/...: {dataset_path}")

        return cls.from_workspace_root(workspace_root, dataset_path)

    @classmethod
    def from_workspace_root(
        cls,
        workspace_root: str | Path,
        dataset_dir: str | Path | None = None,
    ) -> "WorkspacePaths":
        workspace_root = Path(workspace_root).resolve()
        if dataset_dir is None:
            dataset_dir = workspace_root / "data"
        dataset_path = Path(dataset_dir).resolve()

        return cls(
            dataset_dir=dataset_path,
            workspace_root=workspace_root,
            workspace_name=workspace_root.name,
            config_dir=workspace_root / "config",
            data_dir=workspace_root / "data",
            rois_dir=workspace_root / "rois",
            results_detection_dir=workspace_root / "results_detection",
            clustering_cars_dir=workspace_root / "clustering_cars",
            clustering_plates_dir=workspace_root / "clustering_plates",
            artifacts_dir=workspace_root / "artifacts",
            pca_dir=workspace_root / "PCA",
            mad_dir=workspace_root / "MAD",
            convex_hull_dir=workspace_root / "convexHull",
        )

    def ensure_workspace_dirs(self) -> None:
        for path in (
            self.config_dir,
            self.rois_dir,
            self.results_detection_dir,
            self.clustering_cars_dir,
            self.clustering_plates_dir,
            self.artifacts_dir,
            self.pca_dir,
            self.mad_dir,
            self.convex_hull_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    @property
    def roi_file(self) -> Path:
        return self.rois_dir / "roi.json"

    @property
    def pipeline_config_file(self) -> Path:
        return self.config_dir / "pipeline.yaml"

    @property
    def roi_candidates(self) -> tuple[Path, ...]:
        return (
            self.roi_file,
            self.rois_dir / f"roi_{self.workspace_name}.json",
            self.rois_dir / "roi_clustering.json",
        )

    @property
    def negative_roi_file(self) -> Path:
        return self.rois_dir / "roi_negativa.json"

    @property
    def negative_roi_candidates(self) -> tuple[Path, ...]:
        return (
            self.negative_roi_file,
            self.rois_dir / f"roi_negativa_{self.workspace_name}.json",
            self.rois_dir / "roi_polygon.json",
        )

    @property
    def blacklist_file(self) -> Path:
        return self.data_dir / "blacklist_images.txt"

    @property
    def deleted_images_dir(self) -> Path:
        return self.data_dir / "deleted_images"

    @property
    def review_outliers_dir(self) -> Path:
        return self.data_dir / "review_roi_outliers"

    @property
    def centroids_bbox_roi_csv(self) -> Path:
        return self.results_detection_dir / "centroids_bbox_ROI.csv"

    @property
    def centroids_bbox_roi_map_png(self) -> Path:
        return self.results_detection_dir / "mapa_puntos_roi2.png"

    @property
    def test_real_time_states_csv(self) -> Path:
        return self.results_detection_dir / "estado_estacionamiento_test_real_time.csv"

    @property
    def plate_centroids_csv(self) -> Path:
        return self.clustering_plates_dir / "plates_centroids_v1l.csv"

    @property
    def car_clusters_filtered_csv(self) -> Path:
        return self.clustering_cars_dir / "1centroids_bbox_dbscan_scaled_filtered.csv"

    @property
    def car_clusters_filtered_png(self) -> Path:
        return self.clustering_cars_dir / "1centroids_bbox_dbscan_scaled_filtered.png"

    @property
    def car_clusters_without_noise_csv(self) -> Path:
        return self.clustering_cars_dir / "2clusters_without_noise.csv"

    @property
    def car_clusters_with_plaza_candidates(self) -> tuple[Path, ...]:
        return (
            self.clustering_cars_dir / "3clusters_con_plaza_id.csv",
            self.clustering_cars_dir / f"3clusters_con_plaza_id_{self.workspace_name}.csv",
        )

    @property
    def car_clusters_with_plaza_csv(self) -> Path:
        return next(
            (path for path in self.car_clusters_with_plaza_candidates if path.exists()),
            self.car_clusters_with_plaza_candidates[0],
        )

    @property
    def plate_dbscan_csv(self) -> Path:
        return self.clustering_plates_dir / "1plates_centroids_v1l_dbscan.csv"

    @property
    def plate_dbscan_clusters_png(self) -> Path:
        return self.clustering_plates_dir / "plates_dbscan_clusters.png"

    @property
    def plate_plaza_csv(self) -> Path:
        return self.clustering_plates_dir / "2plates_centroids_v1l_dbscan_plaza.csv"

    @property
    def plate_visualization_png(self) -> Path:
        return self.clustering_plates_dir / "plates_dbscan_visualization_plaza.png"

    @property
    def hulls_pkl(self) -> Path:
        return self.artifacts_dir / "zonas_convex.pkl"

    @property
    def hulls_pkl_candidates(self) -> tuple[Path, ...]:
        return (
            self.hulls_pkl,
            self.artifacts_dir / f"zonas_convex_{self.workspace_name}.pkl",
        )

    @property
    def convex_overlay_png(self) -> Path:
        return self.convex_hull_dir / "convex_hull_buffer_overlay.png"

    @property
    def pca_image(self) -> Path:
        return self.pca_dir / "pca_correct_by_plaza.png"

    @property
    def pca_csv(self) -> Path:
        return self.pca_dir / "pca_projection_errors_by_point.csv"

    @property
    def mad_csv(self) -> Path:
        return self.mad_dir / "orientacion_clasificada.csv"

    @property
    def mad_plot(self) -> Path:
        return self.mad_dir / "grafico_orientacion_placas.png"

    @property
    def empty_image_candidates(self) -> tuple[Path, ...]:
        candidates: list[Path] = [self.data_dir / "empty_scene.jpg"]
        candidates.extend(sorted(self.data_dir.glob("*VACIA*.*")))
        candidates.extend(sorted(self.data_dir.glob("*vacia*.*")))
        return tuple(candidates)

    def resolve_roi_file(self) -> Path:
        return first_existing_path(self.roi_candidates, "ROI")

    def resolve_negative_roi_file(self) -> Path:
        return first_existing_path(self.negative_roi_candidates, "ROI negativa")

    def resolve_hulls_pkl(self) -> Path:
        return first_existing_path(self.hulls_pkl_candidates, "PKL de hulls")

    def resolve_empty_image(self) -> Path:
        return first_existing_path(self.empty_image_candidates, "empty base image")
