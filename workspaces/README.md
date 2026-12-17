# Workspaces

One workspace per camera. A workspace is created by the pipeline and contains the images, the intermediate
CSV files and the calibrated artifacts of that camera. **None of this content is distributed with the repository**:
the surveillance frames show vehicles and licence plates of a university car park, and the per-detection CSV files
are derived from them (see `docs/DATA.md`).

Expected layout (created automatically by `WorkspacePaths.ensure_workspace_dirs()`):

```text
workspaces/<camera>/
|-- config/pipeline.yaml        # optional per-camera overrides
|-- data/                       # input frames (not distributed)
|-- rois/                       # roi.json, roi_negativa.json (not distributed)
|-- results_detection/          # vehicle and plate detections
|-- clustering_cars/            # vehicle DBSCAN output, slot identifiers
|-- clustering_plates/          # plate DBSCAN output, slot identifiers
|-- artifacts/                  # zonas_convex.pkl (hull, buffer, centroid, PCA axis per slot)
|-- PCA/                        # per-point angular deviation
`-- MAD/                        # per-slot thresholds and final classification
```

`example_camera/` contains only an empty, documented skeleton.
