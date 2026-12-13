# MT_Project

**Setup and notebook instructions: [SETUP.md](SETUP.md).**

Create the shared Conda environment with [environment.yml](environment.yml),
or use a local `.venv`. See [SETUP.md](SETUP.md) for both options.

## Topic

**ASSESSING THE ROBUSTNESS OF TRUSTMARK INVISIBLE IMAGE WATERMARKING UNDER SEQUENTIAL IMAGE PROCESSING**

This repository contains the code, notebooks, configurations and completed
experiment results for assessing TrustMark invisible image watermarking under
sequential and individual image-processing operations. It is intended to show 
the implementation, saved results and reproduction of the experiments.

## Research objective

The study examines whether an embedded watermark can still be recovered after
downscaling, perspective changes and JPEG compression, separately and in
sequence. It compares the released TrustMark C Compact (ResNet-18) and
TrustMark Q Balanced (ResNet-50) models on COCO 2017 validation set,
using the same image IDs, useful payloads and transformation settings.

This is an evaluation of fixed pretrained models. No training, fine-tuning or
decoder adaptation is performed. Conclusions apply to the documented settings.

## Author

Juliana Dubecka

## Tools and technologies

| Component | Version / specification |
| --- | --- |
| Python | 3.12.0 used in the completed runs |
| TrustMark | 0.9.2 |
| PyTorch / torchvision | 2.15.0 / 0.29.2 |
| NumPy / pandas | 2.5.4 / 3.1.1 |
| Pillow / matplotlib | 13.0.0 / 3.11.2 |
| Notebook kernel | ipykernel 7.4.0 |
| Development interface | VS Code with Microsoft Python and Jupyter extensions |
| Tested hardware | Apple M3 Pro, 18 GiB unified memory |
| Tested operating system / backend | macOS 15.6.1, arm64 / MPS |

The [complete pinned dependency list](requirements.txt) and
[detailed verified specifications](documentation/EXPERIMENT_DETAILS.md) preserve
all recorded versions, checkpoint hashes, random seeds and measurement definitions.

## Repository structure

```text
MT_Project/
├── README.md
├── SETUP.md
├── requirements.txt
├── EXPERIMENT_SPECIFICATIONS.json
├── PROJECT_METADATA.json
├── documentation/
│   └── EXPERIMENT_DETAILS.md
├── data/
│   └── README.md
├── TrustMark_C_Compact_ResNet18/
│   ├── TrustMark_C_Compact_ResNet18.ipynb
│   ├── run_TrustMark_C_Compact_ResNet18.py
│   ├── TrustMark_C_Compact_ResNet18_config.json
│   ├── experiment_utils.py
│   ├── test_transformation_metrics.py
│   ├── outputs/                 # working files; Git-ignored
│   └── results/                 # completed CSV metrics and graphs
└── TrustMark_Q_Balanced_ResNet50/
    ├── TrustMark_Q_Balanced_ResNet50.ipynb
    ├── run_TrustMark_Q_Balanced_ResNet50.py
    ├── TrustMark_Q_Balanced_ResNet50_config.json
    ├── experiment_utils.py
    ├── test_transformation_metrics.py
    ├── outputs/
    └── results/
```

## Requirements

- Python 3.12; the exact recorded interpreter was 3.12.0.
- A Conda environment named `mt_project`, or a local `.venv`, shared by both models.

## Setup and running

See [SETUP.md](SETUP.md) for environment creation, kernel selection and notebook execution.

## Dataset

The experiments use COCO 2017 validation (`val2017`), containing 5,000 source
images. This is the entire validation collection, not the much larger COCO
training set. No dataset annotations are required for this task.

- [COCO website](https://cocodataset.org/)
- [Official validation archive](https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip)
- [Dataset instructions](data/README.md)

## Running the experiments

### Primary compact model

Open [TrustMark C Compact notebook](TrustMark_C_Compact_ResNet18/TrustMark_C_Compact_ResNet18.ipynb),
select `mt_project` (Conda) or `.venv`, then Run All.

### Larger comparison model

Open [TrustMark Q Balanced notebook](TrustMark_Q_Balanced_ResNet50/TrustMark_Q_Balanced_ResNet50.ipynb),
select `mt_project` (Conda) or `.venv`, then Run All.


## Metrics

The experiment measures watermark recovery success, bit accuracy and bit error
rate (BER) after each transformation. PSNR and SSIM measure image similarity
before and after watermarking and transformations. Processing times are also
recorded, and results are saved as tables and graphs for comparing both models.

## Documentation and references

- [Full experimental specifications, environment and limitations](documentation/EXPERIMENT_DETAILS.md)
- [Machine-readable specifications](EXPERIMENT_SPECIFICATIONS.json)
- [TrustMark official implementation and papers](https://github.com/adobe/trustmark)
- [COCO dataset](https://cocodataset.org/)

## Later additional experiment

A separate [perspective strength experiment](additional_experiments/perspective_strength/README.md)
was prepared after the main study. It uses both C and Q on the same full 5,000
COCO validation images, testing perspective alone at 1% through 10%, with 0% as
a clean control. Its code, notebook and results are kept separate from the main
experiment. The earlier 100 image C pilot is labelled as exploratory; full
additional run completion is recorded in its own `status.json`.
