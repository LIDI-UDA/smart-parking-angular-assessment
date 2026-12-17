# Configuration

Parameters are resolved in three layers; later layers override earlier ones:

1. Built-in defaults (`src/pipeline_config.py`).
2. Global defaults (`config/defaults.yaml`).
3. Per-camera overrides (`workspaces/<camera>/config/pipeline.yaml`).

The values in `defaults.yaml` are those reported in the manuscript and are shared by both cameras
(vehicle DBSCAN: `scale_x` = 13.8, `scale_y` = 155.0, `eps` = 1.45, `min_samples` = 35;
plate DBSCAN: `eps` = 75, `min_samples` = 10). Only the region-of-interest polygons are camera specific.
