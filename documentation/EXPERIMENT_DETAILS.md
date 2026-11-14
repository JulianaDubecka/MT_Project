# Experiment details and verified reproducibility specifications

Environment setup and notebook instructions: [SETUP.md](../SETUP.md).
This study evaluates released pretrained TrustMark encoders/decoders under
image transformations. No training, fine-tuning, decoder adaptation or checkpoint
selection is performed. The original encoder and decoder of each model remain fixed.

The settings below describe the completed final C and Q runs, verified against
their saved configuration/environment files. This document contains project-relative paths only.
A machine-readable record is provided in [EXPERIMENT_SPECIFICATIONS.json](../EXPERIMENT_SPECIFICATIONS.json).

## Models and completed runs

Both models were run on the same 5,000 COCO 2017 validation images, with the
same useful-payload generation rule, seed, ECC and transformation definitions.
Each model embeds its own images. C is the primary compact model; Q is the larger
balanced comparison. Their default embedding quality is not equal, so compare
recovery together with measured PSNR/SSIM rather than claiming matched quality.

| Model | Library model_type | Decoder backbone | Completed images | Mean embedding PSNR | Mean embedding SSIM |
| --- | --- | --- | ---: | ---: | ---: |
| TrustMark C Compact (ResNet-18) | `C` | ResNet-18 | 5,000 / 5,000 | 40.0910 dB | 0.990531 |
| TrustMark Q Balanced (ResNet-50) | `Q` | ResNet-50 | 5,000 / 5,000 | 41.9417 dB | 0.992644 |

- Main implementation: Adobe TrustMark Python package 0.9.2.
- Weights: released C and Q checkpoints downloaded by that package;
  this repository does not provide retrained models.
- Encoder/decoder inference uses evaluation mode and disables gradients.
- Watermark removal and bounding-box detector models are not loaded.
Source: [official Adobe TrustMark implementation](https://github.com/adobe/trustmark).

## Tested hardware and runtime

| Component | Recorded / verified value |
| --- | --- |
| Processor / platform | Apple M3 Pro, Apple Silicon arm64 |
| Unified memory | 18 GiB (19,327,352,832 bytes) |
| Operating system in both run records | macOS 15.6.1 |
| Python in both run records | 3.12.0 |
| PyTorch inference device | MPS (Apple GPU) |
| PyTorch CPU threads in the included completed runs | 4 (historical setting) |
| Package installer observed | pip 26.3 |
| VS Code observed on documentation date | 1.145.0, arm64 |
| Microsoft Python extension observed | 2026.10.0 |
| Microsoft Python Debugger extension observed | 2026.6.0 |
| Microsoft Jupyter extension observed | 2025.9.1 |

## Current CPU and resource settings

The active C and Q scripts no longer call `torch.set_num_threads(4)`. They use
PyTorch's default CPU threading and save the observed thread count under
`cpu_threads_observed` in the new run's `environment.json`. The default depends
on the machine and environment; no fixed thread count or CPU utilisation is
promised. The experiment code does not set CPU-thread caps or memory limits,
change macOS power settings, or prevent system sleep.

Device selection remains MPS when available, otherwise CPU. Current runs use
`_DefaultThreads` run names to keep their outputs separate from the included
completed runs. The completed runs used the historical four-thread override;
their saved configurations, timings and source snapshots remain unchanged.
Threading changes can affect runtime, so timing comparisons must account for
this difference. Image preparation, transformations and metric definitions are
unchanged by removing the override.

Environment setup uses `environment.yml` (Conda) or `.venv`; see [SETUP.md](../SETUP.md).

## Python packages

These are the principal packages in the recorded environment:

| Package | Exact version |
| --- | --- |
| `trustmark` | `0.9.2` |
| `torch` | `2.15.0` |
| `torchvision` | `0.29.2` |
| `numpy` | `2.5.4` |
| `pillow` | `13.0.0` |
| `pandas` | `3.1.1` |
| `matplotlib` | `3.11.2` |
| `tqdm` | `4.70.1` |
| `ipykernel` | `7.4.0` |
| `ipython` | `9.18.1` |
| `certifi` | `2026.10.23` |
| `lightning` | `2.6.6` |
| `omegaconf` | `2.4.0` |
| `einops` | `0.8.2` |

[requirements.txt](../requirements.txt) contains the complete pinned environment.

## Dataset

- Release: COCO 2017 validation (`val2017`).
- Source images: 5,000, all used (`image_limit: null`). This is not the full
  COCO training collection, and no training subset is required for this fixed-model check.
- Official archive: [val2017.zip](https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip).
Information and usage terms: [COCO](https://cocodataset.org/).

## Image preparation and watermark settings

| Setting | Value |
| --- | --- |
| EXIF orientation | Applied before preparation |
| Colour representation | RGB, 8-bit channels |
| Prepared source size | 512 × 512 pixels |
| Preparation | Centre crop and LANCZOS resize using Pillow `ImageOps.fit` |
| Small source images | May be upscaled during preparation |
| Embedding mode | Binary |
| ECC | BCH_5 |
| Useful payload | 61 bits |
| Raw encoded word | 100 bits, including payload, ECC and schema bits |
| Embedding strength | 1.0 |
| Embedding merge | TrustMark default, bilinear |
| Main random seed | 20261111 |
| Per-image useful payload | Deterministic independent bit draws from `Random(f"{seed}:{image_filename}:payload")` |
| Clean watermarked storage | PNG |

The original 512-square preparation happens before watermarking. Robustness
resizing happens after watermarking. The prepared original is the reference
for embedding-quality measurements; the watermarked image is the reference for
transformation-quality measurements. Both C and Q use the same per-image useful
payload, but their resulting embedded pixels differ.

## Transformation settings and 20 conditions per image

| Operation / setting | Definition |
| --- | --- |
| Downscale factors | 0.50 and 0.75 |
| Downscaled dimensions | 256 × 256 and 384 × 384 |
| Resize interpolation | Pillow LANCZOS |
| JPEG quality factors | 50 and 75 |
| JPEG implementation | Actual Pillow JPEG encode/decode, RGB |
| JPEG chroma subsampling | `2`, corresponding to 4:2:0 |
| JPEG optimize / progressive | Both False |
| Perspective parameter | 0.10, fixed corner mapping below |
| Perspective interpolation / border | Bicubic / black `(0,0,0)` |
| Perspective canvas | Same size as its input |
| Resize-back between transformations | None |

Perspective source corners `(0,0), (w−1,0), (w−1,h−1), (0,h−1)` map respectively to:
1. `(0.10(w−1), 0.10(h−1))`
2. `(0.90(w−1), 0)`
3. `(w−1, h−1)`
4. `(0, 0.90(h−1))`

This is a defined synthetic projective warp. Pillow requires an output-to-input
sampling map to apply this warp; that implementation is not a later reversal of it.
The transformed image stays warped for both decoding and quality measurement.
