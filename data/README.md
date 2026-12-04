# Dataset and input files

The full image dataset and traffic videos are not committed. They are large, and the training data has source-specific license and attribution conditions. Read [`../docs/dataset-assembly-notes.md`](../docs/dataset-assembly-notes.md) before rebuilding or redistributing it.

Place the final dataset so its `train`, `valid`, and `test` folders are under `data/Indian_Traffic_10_Class/`, then copy `dataset.example.yaml` to `Indian_Traffic_10_Class/data.yaml` and check its `path`. Place the demonstration clip at `data/input_video.mp4`.
