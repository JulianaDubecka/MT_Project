# TrustMark Q Balanced ResNet50

Open **TrustMark_Q_Balanced_ResNet50.ipynb** in VS Code, select the `mt_project` Conda or repository `.venv` kernel and click
**Run All**. The notebook runs the same model-specific Python script, displays
all result tables and nine graphs inline, and also saves them locally.

- Settings: `TrustMark_Q_Balanced_ResNet50_config.json`.
- Python entry point: `run_TrustMark_Q_Balanced_ResNet50.py`.
- Completed report: [results/TrustMark_Q_Balanced_ResNet50_COCO_val2017/RESULTS.md](results/TrustMark_Q_Balanced_ResNet50_COCO_val2017/RESULTS.md).
- New run working files: `outputs/` (Git-ignored).
- Shared source images: `../data/coco/val2017/`.

Use the [repository README](../README.md) for environment creation, dataset setup,
configuration, metrics, reproduction and references. Full verified settings are
in [documentation/EXPERIMENT_DETAILS.md](../documentation/EXPERIMENT_DETAILS.md)
and [EXPERIMENT_SPECIFICATIONS.json](../EXPERIMENT_SPECIFICATIONS.json).

This is fixed pretrained-model evaluation, not training/adaptation. The current
quality method does not reverse perspective. Existing completed results are
included; they can be reviewed without repeating the full experiment. Fresh
reproduction processes all 5,000 images unless the settings explicitly limit them.

Current runs use the `_DefaultThreads` suffix and PyTorch default CPU threading.
Included completed results retain the original four-thread settings and source snapshots.
