# Setup and execution

Run commands from the repository root. Both models share one environment.
Use Python 3.12 (the recorded runs used 3.12.0). For notebooks in VS Code,
install the Microsoft Python and Jupyter extensions.

## Environment

### Conda

```bash
conda env create -f environment.yml
conda activate mt_project
python -m pip check
```

### Alternative: venv

With Python 3.12 selected:

```bash
python -m venv .venv
```

Activate with `source .venv/bin/activate` on macOS/Linux or
`.venv\Scripts\Activate.ps1` in Windows PowerShell, then install:

```bash
python -m pip install -r requirements-portable.txt
python -m pip check
```

Use one environment at a time. `requirements-portable.txt` retains the recorded
versions with platform-specific installation rules; `requirements.txt` preserves
the original macOS package snapshot. Windows/Linux installation remains unverified
and depends on compatible builds of the pinned packages.

## Execution

Open either notebook in VS Code, select the `mt_project` Conda environment or
project `.venv` as the kernel, and run all cells:

- [TrustMark C Compact / ResNet-18](TrustMark_C_Compact_ResNet18/TrustMark_C_Compact_ResNet18.ipynb)
- [TrustMark Q Balanced / ResNet-50](TrustMark_Q_Balanced_ResNet50/TrustMark_Q_Balanced_ResNet50.ipynb)

Notebooks display tables and graphs inline and save them locally. Save the
notebook to retain its displayed outputs. Alternatively, select the same Python
interpreter and launch the corresponding `run_*.py` file through **Run Python
File** or the supplied Run and Debug configuration; scripts save outputs to disk.

## Outputs and resuming

Within each model folder:

| Path | Contents |
| --- | --- |
| `results/<run_name>/RESULTS.md` | Report |
| `results/<run_name>/graphs/` | Nine figures |
| `results/<run_name>/condition_summary.csv` | Aggregated metrics |
| `results/<run_name>/per_image_metrics.csv` | Per-image measurements |
| `outputs/<run_name>/` | Resumable records, watermarked images and examples |

Use a new `run_name` after changes, and run only one process per run name.

See [experiment details](documentation/EXPERIMENT_DETAILS.md) for scientific
settings and [recorded specifications](EXPERIMENT_SPECIFICATIONS.json) for the
original run environment.

## Additional perspective experiment

Use the same environment. Open
`additional_experiments/perspective_strength/Additional_perspective_experiment.ipynb`,
select the project interpreter and run all cells. The default processes all 5,000
validation images for C and Q; tables and graphs are displayed and saved in that
folder. See its README for outputs and resuming.
