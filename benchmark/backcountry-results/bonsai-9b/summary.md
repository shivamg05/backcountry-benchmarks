# Backcountry vs Control

Generated 2026-12-10 02:01:50. Each pair: the same request, seed and settings, run in a fresh process per arm (Control: BACKCOUNTRY_OFF=1), arm order alternating by block. Only pairs whose Backcountry arm was verified active (and Control verified off) are counted.

## Headlines

- Up to 1.49x decode speed (Bonsai 2 9B, 2048 output tokens)

## Bonsai 2 9B

| max tokens | n | exact | length-stop C/B | decode tok/s C | decode tok/s B | decode speedup | prefill speedup | TTFT s C/B | end-to-end speedup | peak GB C/B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 12 | 12/12 | 100%/100% | 27.09 | 40.08 | **1.48x** | 1.05x | 0.697/0.667 | 1.44x | 3.12/3.12 |
| 512 | 12 | 12/12 | 100%/100% | 26.95 | 40.17 | **1.49x** | 1.04x | 0.775/0.745 | 1.47x | 3.18/3.18 |
| 1024 | 12 | 12/12 | 100%/100% | 26.80 | 40.02 | **1.49x** | 1.04x | 0.837/0.806 | 1.48x | 3.22/3.22 |
| 2048 | 12 | 12/12 | 100%/100% | 26.45 | 39.51 | **1.49x** | 1.03x | 0.914/0.883 | 1.49x | 3.28/3.28 |

