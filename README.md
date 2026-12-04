# Intelligent Traffic Monitoring with Vehicle Classification and Tracking

A student project that detects and classifies ten road-vehicle classes in roadside video, tracks them with ByteTrack, counts confirmed project IDs once, estimates traffic load using configurable passenger-car-unit (PCU) weights, and flags ambulance, firetruck, and police detections for priority handling.

The final video workflow uses a custom ten-class YOLOv8s model plus a COCO-pretrained YOLOv8s motorcycle detector. Their detections are merged with duplicate suppression. A project-level identity layer reconnects brief tracker gaps, and a vehicle is counted only after it has been observed for more than 1.2 seconds and appears in at least 70% of the confirmation window. Emergency flags are software output only; the project does not control traffic signals or compute live routes.

## Repository layout

- `src/traffic_video.py` — final two-stream YOLOv8s + ByteTrack video pipeline.
- `notebooks/` — dataset work, three model-development stages, and historical experiments. See its README for the order.
- `models/best.pt` — final custom checkpoint; `models/first_run_best.pt` supports the earlier SAHI experiment.
- `data/` — dataset instructions and a YAML template. The full dataset and demo video are local files and are not committed.
- `docs/` — final report, dataset assembly notes, and the figures used in the report.

## Setup

Use Python 3.10 or newer. Create and activate a virtual environment, then install the project dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU training, install a PyTorch build that matches the installed CUDA driver using the official PyTorch installation selector before running the notebooks. CPU inference is possible but much slower.

## Prepare local data

1. Read `docs/dataset-assembly-notes.md`, including the source-license notes.
2. Place the final YOLO dataset under `data/Indian_Traffic_10_Class/` with `train/images`, `train/labels`, `valid/images`, `valid/labels`, `test/images`, and `test/labels`.
3. Copy `data/dataset.example.yaml` to `data/Indian_Traffic_10_Class/data.yaml`; adjust its `path` to the dataset root.
4. Place a test video at `data/input_video.mp4`.

The dataset assembly script used for the final merge is no longer available, and some source-download details are uncertain. The notes identify what is verified and what cannot be reproduced exactly. Do not treat the current notebook as a bit-for-bit dataset rebuild recipe.

## Run the final video pipeline

From the repository root, run:

```powershell
python src/traffic_video.py
```

The script expects `models/best.pt` and `data/input_video.mp4`. Ultralytics downloads `yolov8s.pt` for the auxiliary motorcycle detector on first use. It writes the annotated video under `outputs/`. The script uses CUDA device 0 by default; set `DEVICE = "cpu"` in `src/traffic_video.py` if CUDA is unavailable.

## Reproduce training and validation

Open `notebooks/04_final_training_and_tracking.ipynb` from the repository root. It expects the dataset YAML at `data/Indian_Traffic_10_Class/data.yaml`. Training outputs are written under `runs/` and are ignored by Git. The saved report metrics are validation results; the final notebook does not contain a test-split evaluation or a manually annotated video-tracking benchmark.

## Reported validation results

The final checkpoint achieved 80.56% precision, 77.72% recall, 81.55% mAP@50, and 59.33% mAP@50-95 on 1,364 validation images and 1,890 retained labeled instances. These are detection metrics, not tracking or vehicle-count accuracy. See the final report in `docs/` for class-wise metrics and limitations.

## Contributors

- Vansh Patel — 231040011032
- Shrey Chaudhari — 231040011027
- Faculty guide: Dr. Ravi Bhandari, IITRAM
