# TrustMark_C_Compact_ResNet18: additional perspective experiment

5000 fixed COCO validation images; 11 strengths; perspective only.
The same clean watermarked image starts every transformation. No downscaling/JPEG or inverse warp.
Success means ECC accepts AND the full original 61 bit useful message is recovered.

| Corner offset | Successful messages | Recovery | Raw bit accuracy |
| ---: | ---: | ---: | ---: |
| 10% | 0/5000 | 0.0% | 62.02% |
| 9% | 0/5000 | 0.0% | 64.81% |
| 8% | 0/5000 | 0.0% | 69.30% |
| 7% | 4/5000 | 0.1% | 75.89% |
| 6% | 290/5000 | 5.8% | 83.84% |
| 5% | 1529/5000 | 30.6% | 90.87% |
| 4% | 3293/5000 | 65.9% | 95.54% |
| 3% | 4373/5000 | 87.5% | 98.01% |
| 2% | 4779/5000 | 95.6% | 99.06% |
| 1% | 4910/5000 | 98.2% | 99.52% |
| 0% | 4963/5000 | 99.3% | 99.72% |

## Largest tested nonzero offset meeting each observed recovery level

- At least one exact recovery: 7%.
- At least 50% exact recovery: 4%.
- At least 90% exact recovery: 2%.

This later additional experiment is separate from the main 20 condition study; it does not establish a universal cutoff.
Recovery need not be monotonic per image. The transition can lie between tested offsets.
Sample results do not establish performance on untested images or other warp patterns.
The CSV includes Wilson intervals and recovery conditional on clean message recovery.
Raw bit accuracy is measured on all 100 coded bits before ECC. ECC acceptance alone is not success.
Elapsed for this invocation: 3859.7 seconds. Cached records keep their earlier timings.
