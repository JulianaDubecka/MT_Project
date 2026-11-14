# TrustMark Q Balanced (ResNet-50) — transformation-only evaluation

Dataset scope: **val2017**. Evaluated **5,000 source images**; no adaptation or training split.

| Condition | Successful / total | Message recovery | Raw bit accuracy | ECC success |
| --- | ---: | ---: | ---: | ---: |
| clean | 4992 / 5000 | 99.84% | 99.93% | 99.84% |
| resize_0.5 | 4990 / 5000 | 99.80% | 99.92% | 99.82% |
| resize_0.75 | 4991 / 5000 | 99.82% | 99.92% | 99.82% |
| jpeg_50 | 4849 / 5000 | 96.98% | 99.20% | 97.04% |
| jpeg_75 | 4958 / 5000 | 99.16% | 99.71% | 99.22% |
| resize_jpeg_0.5_50 | 4238 / 5000 | 84.76% | 97.26% | 85.14% |
| jpeg_resize_0.5_50 | 4828 / 5000 | 96.56% | 99.17% | 96.60% |
| resize_jpeg_0.5_75 | 4759 / 5000 | 95.18% | 98.86% | 95.26% |
| jpeg_resize_0.5_75 | 4955 / 5000 | 99.10% | 99.69% | 99.14% |
| resize_jpeg_0.75_50 | 4673 / 5000 | 93.46% | 98.60% | 93.52% |
| jpeg_resize_0.75_50 | 4846 / 5000 | 96.92% | 99.19% | 97.00% |
| resize_jpeg_0.75_75 | 4916 / 5000 | 98.32% | 99.50% | 98.34% |
| jpeg_resize_0.75_75 | 4962 / 5000 | 99.24% | 99.71% | 99.30% |
| perspective_only | 0 / 5000 | 0.00% | 50.58% | 2.76% |
| chain_0.5_50 | 0 / 5000 | 0.00% | 50.00% | 2.90% |
| chain_0.5_75 | 0 / 5000 | 0.00% | 50.20% | 2.98% |
| chain_0.75_50 | 0 / 5000 | 0.00% | 50.25% | 2.54% |
| chain_0.75_75 | 0 / 5000 | 0.00% | 50.25% | 2.66% |
| resize_perspective_0.5 | 0 / 5000 | 0.00% | 50.63% | 2.70% |
| resize_perspective_0.75 | 0 / 5000 | 0.00% | 50.62% | 2.80% |

## Quality and interpretation

Embedding PSNR/SSIM compare the prepared original with its watermarked copy, once per image.
Transformation PSNR/SSIM compare each actual transformed image with the watermarked reference, without reversing perspective or excluding its borders. If dimensions differ, LANCZOS resizing matches the reference dimensions for scoring only. These are pixel-similarity scores affected by geometric displacement and any resizing, not proof of perceptual quality.
The decoder receives the actual transformed image before any size matching used for scoring. PSNR covers all pixels; SSIM uses valid 11x11 windows, with no geometric overlap mask.
PSNR infinity is stored as null plus an explicit infinity flag/count. Finite PSNR chart means exclude infinite observations and are labelled accordingly.
Complete-message recovery requires successful ECC AND an exact match with the original 61-bit useful payload. Raw bit accuracy/BER are measured over all 100 coded bits.
Exact recovery intervals: Wilson 95%. Bit accuracy intervals: bootstrap of independent source images, retaining coded bits within each image. No false-positive-rate claim is made.
All charts are in graphs/. Transformation-only results do not establish an adaptation benefit. Prior observed images are included in this descriptive whole-collection evaluation; this is not an untouched final adaptation test.
