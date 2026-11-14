# COCO source images

The source image dataset is not bundled in this repository. The experiment
checks for all 5,000 files under `data/coco/val2017/`, downloads the official COCO
2017 validation archive if needed, validates its ZIP contents and records the
archive hash. No annotation download is needed for these watermark experiments.
Both models use this same source collection. See the repository README for details.
