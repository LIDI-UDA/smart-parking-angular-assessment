# Data description and availability

## What is not distributed

| Material | Reason |
|---|---|
| Surveillance frames and plate crops | They show vehicles, licence plates and the layout of a university car park |
| Per-detection CSV files (vehicle and plate centroids, one row per detection) | Derived from the frames; they reveal the occupation patterns of the car park |
| ROI polygons, convex-hull artifacts (`zonas_convex.pkl`) | They describe the layout of the monitored site |
| Raw surveillance video | Privacy |
| Annotation sheets of the raters and the annotation web application | Raters' individual labels and the images shown to them |

Because the data are sensitive, no dataset DOI is provided. Aggregated results are given in `results/` and in the
manuscript. Licence-plate numbers are never read or stored.

## Schema of the per-detection files

These schemas allow the pipeline to be applied to other sites.

### Dataset attributes (spatial clustering stage)

| Attribute | Description |
|---|---|
| Timestamp | Timestamp extracted from the image filename |
| ImageFilename | Name of the processed image |
| SlotID | Parking slot identifier (initialised to −1) |
| CentroidX, CentroidY | Bounding-box centroid in pixels |
| ClusterLabel | DBSCAN cluster identifier (initialised to −1) |
| BBoxPerimeter | Perimeter of the bounding box in pixels |
| LateralDistance, FrontalDistance | Distances relative to the ROI coordinate system |
| x1, y1, x2, y2 | Corners of the bounding box |

### Output per detected vehicle

| Field | Type | Description |
|---|---|---|
| ImageFilename | text | Processed image |
| Timestamp, CaptureDate, CaptureTime | text | Parsed from the filename |
| SlotID | integer | Assigned slot (−1 if unassigned) |
| Status | text | Properly / Irregularly / Improperly Parked, No Plate, Not Allowed |
| CentroidX, CentroidY | decimal | Vehicle centroid (pixels) |
| PlateCentroidX, PlateCentroidY | decimal | Plate centroid (null if no plate) |
| AngularDeviation | decimal | θ<sub>n</sub> in degrees (null if no plate) |
| VehicleInside | boolean | Vehicle centroid inside its slot hull |
| VehicleConfidence, PlateConfidence | decimal | YOLO confidences |
| VehicleClassID | integer | COCO class of the detection |
| VehicleTopLeftX/Y, VehicleBottomRightX/Y | decimal | Vehicle bounding box |

The column names in the code's CSV files are in Spanish (e.g. `plaza_id`, `x_cen`, `y_cen`, `x_platecen`,
`y_platecen`, `nombre_imagen`, `fecha_hora`); the table above uses the names of the manuscript.
