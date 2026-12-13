# TrustMark_Q_Balanced_ResNet50: additional perspective experiment

5000 fixed COCO validation images; 11 strengths; perspective only.
The same clean watermarked image starts every transformation. No downscaling/JPEG or inverse warp.
Success means ECC accepts AND the full original 61 bit useful message is recovered.

| Corner offset | Successful messages | Recovery | Raw bit accuracy |
| ---: | ---: | ---: | ---: |
| 10% | 0/5000 | 0.0% | 50.58% |
| 9% | 0/5000 | 0.0% | 51.59% |
| 8% | 0/5000 | 0.0% | 54.37% |
| 7% | 0/5000 | 0.0% | 60.37% |
| 6% | 1/5000 | 0.0% | 70.34% |
| 5% | 307/5000 | 6.1% | 82.89% |
| 4% | 2726/5000 | 54.5% | 93.81% |
| 3% | 4626/5000 | 92.5% | 98.51% |
| 2% | 4932/5000 | 98.6% | 99.60% |
| 1% | 4980/5000 | 99.6% | 99.86% |
| 0% | 4992/5000 | 99.8% | 99.93% |

## Largest tested nonzero offset meeting each observed recovery level

- At least one exact recovery: 6%.
- At least 50% exact recovery: 4%.
- At least 90% exact recovery: 3%.

This later additional experiment is separate from the main 20 condition study; it does not establish a universal cutoff.
Recovery need not be monotonic per image. The transition can lie between tested offsets.
Sample results do not establish performance on untested images or other warp patterns.
The CSV includes Wilson intervals and recovery conditional on clean message recovery.
Raw bit accuracy is measured on all 100 coded bits before ECC. ECC acceptance alone is not success.
Elapsed for this invocation: 3964.7 seconds. Cached records keep their earlier timings.
