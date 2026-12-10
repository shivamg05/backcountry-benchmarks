# Backcountry vs Control

Generated 2026-12-10 02:07:04. Each pair: the same request, seed and settings, run in a fresh process per arm (Control: BACKCOUNTRY_OFF=1), arm order alternating by block. Only pairs whose Backcountry arm was verified active (and Control verified off) are counted.

## Headlines

- Up to 1.31x decode speed (Gemma 4 26B, 2048 output tokens)

## Gemma 4 26B

| max tokens | n | exact | length-stop C/B | decode tok/s C | decode tok/s B | decode speedup | prefill speedup | TTFT s C/B | end-to-end speedup | peak GB C/B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 12 | 12/12 | 100%/100% | 76.55 | 96.31 | **1.26x** | 1.12x | 0.254/0.226 | 1.25x | 14.42/14.42 |
| 512 | 12 | 12/12 | 100%/100% | 75.63 | 95.14 | **1.26x** | 1.12x | 0.270/0.242 | 1.25x | 14.47/14.47 |
| 1024 | 12 | 12/12 | 100%/100% | 73.20 | 92.62 | **1.27x** | 1.09x | 0.287/0.265 | 1.26x | 14.52/14.51 |
| 2048 | 12 | 12/12 | 83%/83% | 68.69 | 89.80 | **1.31x** | 1.07x | 0.297/0.278 | 1.31x | 14.53/14.53 |

