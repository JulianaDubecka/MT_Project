# Earlier exploratory run: C only, 100 images, 16 November 2026

This is the earlier pilot, not the new full validation result.

# TrustMark_C_Compact_ResNet18: perspective strength exploration

100 fixed COCO validation images; 16 strengths; perspective only.
The same clean watermarked image starts every transformation. No downscaling/JPEG or inverse warp.
Success means ECC accepts AND the full original 61 bit useful message is recovered.

| Corner offset | Successful messages | Recovery | Raw bit accuracy |
| ---: | ---: | ---: | ---: |
| 10% | 0/100 | 0.0% | 62.61% |
| 9% | 0/100 | 0.0% | 65.51% |
| 8% | 0/100 | 0.0% | 70.47% |
| 7% | 0/100 | 0.0% | 76.12% |
| 6% | 3/100 | 3.0% | 84.16% |
| 5% | 29/100 | 29.0% | 91.08% |
| 4% | 73/100 | 73.0% | 96.08% |
| 3% | 89/100 | 89.0% | 98.26% |
| 2.5% | 90/100 | 90.0% | 98.74% |
| 2% | 97/100 | 97.0% | 99.04% |
| 1.5% | 98/100 | 98.0% | 99.43% |
| 1% | 98/100 | 98.0% | 99.54% |
| 0.75% | 99/100 | 99.0% | 99.62% |
| 0.5% | 99/100 | 99.0% | 99.71% |
| 0.25% | 99/100 | 99.0% | 99.67% |
| 0% | 99/100 | 99.0% | 99.61% |

## Largest tested nonzero offset meeting each observed recovery level

- At least one exact recovery: 6%.
- At least 50% exact recovery: 4%.
- At least 90% exact recovery: 2.5%.

These are exploratory sample results, not a universal cutoff or a training/adaptation result.
Recovery need not be monotonic per image. The transition can lie between tested offsets.
Sample results do not establish performance on untested images or other warp patterns.
The CSV includes Wilson intervals and recovery conditional on clean message recovery.
Raw bit accuracy is measured on all 100 coded bits before ECC. ECC acceptance alone is not success.
Elapsed for this invocation: 106.9 seconds. Cached records keep their earlier timings.
