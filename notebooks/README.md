# Notebook guide

| Notebook | Purpose | Status |
| --- | --- | --- |
| `01_dataset_download_and_inspection.ipynb` | Source downloads and dataset inspection | Historical assembly notebook; credentials are entered interactively. |
| `02_initial_yolov8s_training.ipynb` | First detector run and evaluation | Earlier run. |
| `03_sahi_inference_experiment.ipynb` | Tiled-inference experiment | Exploratory; not the final tracker. |
| `04_final_training_and_tracking.ipynb` | Final v2 training, validation, and launch of the final script | Main notebook. |
| `archive/05_pre_final_training_snapshot.ipynb` | Earlier training and inference snapshot | For history only. |
| `archive/06_early_tracking_prototype.ipynb` | Early single-stream tracker prototype | Superseded. |
| `archive/07_end_to_end_walkthrough_snapshot.ipynb` | Earlier documented workflow | Reference snapshot. |

All saved outputs were cleared to reduce repository size and prevent machine-specific paths or output artifacts from being mistaken for reproducible results. The final inference implementation is `../src/traffic_video.py`.
