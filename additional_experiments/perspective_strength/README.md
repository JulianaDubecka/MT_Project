# Additional experiment: perspective distortion from 1% to 10%

This additional experiment was prepared after the main sequential processing study.
It investigates perspective strength separately, following the recovery loss seen
at the original 10% setting. It does not replace or retrospectively change the main
experiment. The earlier 100 image exploration is stored separately below.

## Dataset and settings

Both TrustMark C Compact (ResNet-18) and TrustMark Q Balanced (ResNet-50) use the
same complete COCO 2017 validation set: **5,000 images per model**. Image IDs and
SHA-256 hashes must match the saved main experiment manifest. No training occurs.

The main experiment's preparation and watermark settings are retained: EXIF
correction, RGB, centre crop with LANCZOS to 512 × 512, seed 20261111, deterministic
61 bit binary payload per filename, BCH_5, 100 coded bits, embedding strength 1.0,
and the same checkpoints and package environment. Matching saved watermarked PNGs
are reused when available. Otherwise the same watermarks are generated locally.
A fresh checkout does not require the author's local caches.

Perspective offsets are **1%, 2%, …, 10%**, plus **0% as the clean control**:
11 conditions × 5,000 images = 55,000 measurements per model, 110,000 for C and Q.
Each condition starts from the same watermarked image. No downscaling or JPEG is
applied. There is no inverse warp or rotation search. Percentages describe corner
coordinate offsets, not angles. The canvas remains 512 × 512, with bicubic
sampling and black borders. The corner mapping is identical to the main study.

The current scripts leave CPU threading at PyTorch defaults and select MPS when
available, otherwise CPU. The completed main runs used four CPU threads; runtime
comparisons must account for this difference. The environment and observed thread
count are recorded. No system resource or power settings are changed.

## Run on your Mac in VS Code

Use the existing experiment `.venv`; no new packages are needed.
Open **Additional_perspective_experiment.ipynb**, select that Python kernel and
choose **Run All**. C runs first, then Q, on all 5,000 images each. The notebook
prints summaries and displays the saved graphs inline. Save the notebook to retain
its outputs. Keep the computer awake during execution.

The Python entry point is `run_perspective_strength_study.py`; it can also be
launched with Run Python File. Default settings are in
`perspective_strength_config.json`. `image_limit: null` means the full dataset.
Resume by running again with unchanged code/settings/environment. Use a new
`run_name` after changes. Run only one instance of a run name.

## Outputs

`results/<run_name>_n5000/` contains separate `C/`, `Q/` and `comparison/` folders.
Each model saves a report, summary and per image CSVs, embedding quality, four
figures, input manifest, checkpoint/package information, source snapshot and status.
Comparison figures show C and Q recovery and raw bit accuracy on the same images.
`status.json` distinguishes a completed full dataset run from a small code check.
No full dataset results are claimed before the notebook finishes.

Metrics: exact payload recovery, successes/failures, Wilson 95% recovery intervals,
raw bit accuracy and BER, 1,000 source image bootstrap intervals for bit accuracy,
ECC acceptance and wrong accepted messages, exact codeword recovery, embedding
PSNR/SSIM, transformed image PSNR/SSIM and processing times. Perspective stays
warped for quality scoring; borders are included. Clean PSNR is infinite and stored
as null with an infinity flag. ECC acceptance alone is not correct recovery.
Clean and 10% controls are compared with the saved main experiment results.

Working caches and example images stay under Git ignored `outputs/`. Reports,
CSV results and graph files under `results/` can be committed after your run.
Validation runs using `--limit` have separate names and are excluded from Git.

## Earlier exploration

`exploratory_100_images_2026_11_16/` contains the already completed **C only, 100
image pilot**, with 16 strength settings. Its reports and graphs are historical
exploratory evidence, not the new full validation result and not Q results.

See the repository [setup](../../SETUP.md) and [main experiment details](../../documentation/EXPERIMENT_DETAILS.md).
