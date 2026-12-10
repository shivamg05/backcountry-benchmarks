# Backcountry vs Control

Generated 2026-12-10 02:40:35. Each pair: the same request, seed and settings, run in a fresh process per arm (Control: BACKCOUNTRY_OFF=1), arm order alternating by block. Only pairs whose Backcountry arm was verified active (and Control verified off) are counted.

## Headlines

- Up to 1.12x decode speed (Gemma 4 26B, 256 output tokens)
- Up to 1.13x images per minute (FLUX.2 Klein, 512 px (square))
- Up to 1.62x realtime factor (Whisper, 30 s of audio)

## Gemma 4 26B

| max tokens | n | exact | length-stop C/B | decode tok/s C | decode tok/s B | decode speedup | prefill speedup | TTFT s C/B | end-to-end speedup | peak GB C/B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 12 | 12/12 | 100%/100% | 39.24 | 43.79 | **1.12x** | 1.02x | 0.452/0.445 | 1.11x | 14.40/14.40 |
| 512 | 12 | 12/12 | 100%/100% | 38.59 | 43.04 | **1.12x** | 1.04x | 0.499/0.476 | 1.11x | 14.47/14.47 |
| 1024 | 10 | 0/10 | 100%/100% | 37.79 | 41.96 | **1.11x** | 1.01x | 0.516/0.509 | 1.11x | 14.51/14.51 |

_Note: some outputs differ between arms (see `exact` and the raw JSONL)._

## FLUX.2 Klein

| size px | n | exact | latency s C | latency s B | images/min C | images/min B | speedup | peak GB C/B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 12 | 12/12 | 13.873 | 12.314 | 4.33 | 4.87 | **1.13x** | 16.71/18.39 |
| 1024 | 12 | 12/12 | 45.561 | 40.810 | 1.32 | 1.47 | **1.12x** | 17.42/20.61 |

## Whisper

| audio s | n | exact | latency s C | latency s B | realtime C | realtime B | speedup | peak GB C/B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 15 | 12 | 12/12 | 1.720 | 1.545 | 8.7x | 9.7x | **1.11x** | 2.14/2.21 |
| 30 | 12 | 12/12 | 2.502 | 1.582 | 12.2x | 19.8x | **1.62x** | 2.14/2.20 |
| 60 | 12 | 12/12 | 3.818 | 2.761 | 15.7x | 21.8x | **1.38x** | 2.15/2.22 |
| 120 | 12 | 12/12 | 7.193 | 5.501 | 17.1x | 22.0x | **1.28x** | 2.15/2.25 |

