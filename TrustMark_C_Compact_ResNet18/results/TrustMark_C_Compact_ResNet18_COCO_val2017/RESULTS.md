# TrustMark C Compact (ResNet-18) — transformation-only evaluation

Dataset scope: **val2017**. Evaluated **5,000 source images**; no adaptation or training split.

| Condition | Successful / total | Message recovery | Raw bit accuracy | ECC success |
| --- | ---: | ---: | ---: | ---: |
| clean | 4963 / 5000 | 99.26% | 99.72% | 99.26% |
| resize_0.5 | 4955 / 5000 | 99.10% | 99.72% | 99.10% |
| resize_0.75 | 4963 / 5000 | 99.26% | 99.71% | 99.26% |
| jpeg_50 | 4850 / 5000 | 97.00% | 99.21% | 97.20% |
| jpeg_75 | 4925 / 5000 | 98.50% | 99.54% | 98.52% |
| resize_jpeg_0.5_50 | 4437 / 5000 | 88.74% | 97.87% | 88.94% |
| jpeg_resize_0.5_50 | 4852 / 5000 | 97.04% | 99.21% | 97.16% |
| resize_jpeg_0.5_75 | 4803 / 5000 | 96.06% | 99.04% | 96.24% |
| jpeg_resize_0.5_75 | 4926 / 5000 | 98.52% | 99.52% | 98.54% |
| resize_jpeg_0.75_50 | 4770 / 5000 | 95.40% | 98.92% | 95.48% |
| jpeg_resize_0.75_50 | 4852 / 5000 | 97.04% | 99.21% | 97.22% |
| resize_jpeg_0.75_75 | 4898 / 5000 | 97.96% | 99.41% | 98.02% |
| jpeg_resize_0.75_75 | 4927 / 5000 | 98.54% | 99.52% | 98.56% |
| perspective_only | 0 / 5000 | 0.00% | 62.02% | 1.64% |
| chain_0.5_50 | 0 / 5000 | 0.00% | 58.59% | 2.24% |
| chain_0.5_75 | 0 / 5000 | 0.00% | 60.28% | 2.02% |
| chain_0.75_50 | 0 / 5000 | 0.00% | 59.65% | 2.00% |
| chain_0.75_75 | 0 / 5000 | 0.00% | 60.86% | 1.80% |
| resize_perspective_0.5 | 0 / 5000 | 0.00% | 62.25% | 1.92% |
| resize_perspective_0.75 | 0 / 5000 | 0.00% | 62.04% | 1.94% |

## Quality and interpretation

Embedding PSNR/SSIM compare the prepared original with its watermarked copy, once per image.
Transformation PSNR/SSIM compare each actual transformed image with the watermarked reference, without reversing perspective or excluding its borders. If dimensions differ, LANCZOS resizing matches the reference dimensions for scoring only. These are pixel-similarity scores affected by geometric displacement and any resizing, not proof of perceptual quality.
The decoder receives the actual transformed image before any size matching used for scoring. PSNR covers all pixels; SSIM uses valid 11x11 windows, with no geometric overlap mask.
PSNR infinity is stored as null plus an explicit infinity flag/count. Finite PSNR chart means exclude infinite observations and are labelled accordingly.
Complete-message recovery requires successful ECC AND an exact match with the original 61-bit useful payload. Raw bit accuracy/BER are measured over all 100 coded bits.
Exact recovery intervals: Wilson 95%. Bit accuracy intervals: bootstrap of independent source images, retaining coded bits within each image. No false-positive-rate claim is made.
All charts are in graphs/. Transformation-only results do not establish an adaptation benefit. Prior observed images are included in this descriptive whole-collection evaluation; this is not an untouched final adaptation test.
