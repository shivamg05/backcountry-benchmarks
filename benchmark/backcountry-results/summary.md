# Backcountry vs Control

Generated 2026-12-11 02:22:11. Each pair: the same request, seed and settings, run in a fresh process per arm (Control: BACKCOUNTRY_OFF=1), arm order alternating by block. Only pairs whose Backcountry arm was verified active (and Control verified off) are counted.

**Key:** **C** = Control (the stock path, `BACKCOUNTRY_OFF=1`), **B** = Backcountry; a `C/B` column shows Control first, then Backcountry. A speedup is Backcountry over Control (higher is better), worked out from the mean of each arm. **n** = pairs counted; **exact** = pairs whose outputs were byte-identical in both arms; **length-stop** = share of replies that hit the token limit; **TTFT** = time to first token; **end-to-end** = request to the last token (or finished image / transcript); **peak GB** = peak memory.

## Headlines

- Up to 1.61x decode speed (Qwen3 8B, 512 output tokens)
- Up to 1.49x decode speed (Bonsai 2 9B, 2048 output tokens)
- Up to 1.31x decode speed (Gemma 4 26B, 2048 output tokens)
- Up to 1.08x decode speed (turn 2) (LFM3-VL, 2048 output tokens)
- Up to 1.84x end-to-end and 2.11x TTFT per turn (LFM3-VL multi-turn, turn 5 with 4 earlier images in the history)
- Up to 1.13x images per minute (FLUX.2 Klein, 512 px (square))
- Up to 1.62x realtime factor (Whisper, 30 s of audio)

## Qwen3 8B

| max tokens | n | exact | length-stop C/B | decode tok/s C | decode tok/s B | decode speedup | prefill speedup | TTFT s C/B | end-to-end speedup | peak GB C/B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 12 | 12/12 | 100%/100% | 22.23 | 34.57 | **1.55x** | 0.91x | 0.687/0.756 | 1.48x | 4.85/5.24 |
| 512 | 12 | 12/12 | 100%/100% | 22.16 | 35.62 | **1.61x** | 0.93x | 0.742/0.797 | 1.56x | 4.87/5.28 |
| 1024 | 12 | 12/12 | 100%/100% | 21.32 | 32.62 | **1.53x** | 0.92x | 0.820/0.894 | 1.49x | 4.88/5.47 |
| 2048 | 12 | 12/12 | 100%/100% | 20.09 | 31.66 | **1.58x** | 0.97x | 0.921/0.947 | 1.56x | 5.05/5.80 |

## Bonsai 2 9B

| max tokens | n | exact | length-stop C/B | decode tok/s C | decode tok/s B | decode speedup | prefill speedup | TTFT s C/B | end-to-end speedup | peak GB C/B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 12 | 12/12 | 100%/100% | 27.09 | 40.08 | **1.48x** | 1.05x | 0.697/0.667 | 1.44x | 3.12/3.12 |
| 512 | 12 | 12/12 | 100%/100% | 26.95 | 40.17 | **1.49x** | 1.04x | 0.775/0.745 | 1.47x | 3.18/3.18 |
| 1024 | 12 | 12/12 | 100%/100% | 26.80 | 40.02 | **1.49x** | 1.04x | 0.837/0.806 | 1.48x | 3.22/3.22 |
| 2048 | 12 | 12/12 | 100%/100% | 26.45 | 39.51 | **1.49x** | 1.03x | 0.914/0.883 | 1.49x | 3.28/3.28 |

## Gemma 4 26B

| max tokens | n | exact | length-stop C/B | decode tok/s C | decode tok/s B | decode speedup | prefill speedup | TTFT s C/B | end-to-end speedup | peak GB C/B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 12 | 12/12 | 100%/100% | 76.55 | 96.31 | **1.26x** | 1.12x | 0.254/0.226 | 1.25x | 14.42/14.42 |
| 512 | 12 | 12/12 | 100%/100% | 75.63 | 95.14 | **1.26x** | 1.12x | 0.270/0.242 | 1.25x | 14.47/14.47 |
| 1024 | 12 | 12/12 | 100%/100% | 73.20 | 92.62 | **1.27x** | 1.09x | 0.287/0.265 | 1.26x | 14.52/14.51 |
| 2048 | 12 | 12/12 | 83%/83% | 68.69 | 89.80 | **1.31x** | 1.07x | 0.297/0.278 | 1.31x | 14.53/14.53 |

## LFM3-VL

| max tokens | n | exact | length-stop C/B | decode tok/s C | decode tok/s B | decode speedup | prefill speedup | TTFT s C/B | end-to-end speedup | peak GB C/B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 12 | 12/12 | 8%/8% | 74.99 | 73.36 | **0.98x** | 1.30x | 2.623/1.972 | 1.13x | 2.43/2.40 |
| 512 | 12 | 12/12 | 8%/8% | 75.08 | 76.91 | **1.02x** | 1.30x | 2.631/1.984 | 1.10x | 2.43/2.40 |
| 1024 | 12 | 12/12 | 0%/0% | 74.87 | 76.59 | **1.02x** | 1.30x | 2.651/1.997 | 1.09x | 2.43/2.40 |
| 2048 | 12 | 12/12 | 0%/0% | 74.73 | 80.69 | **1.08x** | 1.30x | 2.661/2.006 | 1.11x | 2.42/2.40 |

Each request is turn 2 of a two-image conversation (turn 1: one image, reply up to 128 tokens); turn 2 adds a second image and is the one timed. For longer conversations see LFM3-VL multi-turn below.

## LFM3-VL multi-turn

12 5-turn visual conversations from `run_lfm3_multiturn.py`. Each turn adds a new image and the whole history (earlier images, questions and replies) is sent again; replies are capped at 256 tokens. Both arms run each conversation in a fresh process, arm order alternating by block of conversations. Speedups are the ratio of the means, as in the tables above; end-to-end is the whole turn, request to last token.

| turn | earlier images | n | exact | prompt tok | TTFT s C/B | TTFT speedup | prefill tok/s C/B | decode tok/s C/B | turn s C/B | end-to-end speedup | peak GB C/B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 12 | 12/12 | 1101 | 1.626/1.578 | 1.03x | 722/742 | 77.1/73.0 | 2.466/2.467 | **1.00x** | 2.33/2.33 |
| 2 | 1 | 12 | 12/12 | 1979 | 2.904/2.441 | 1.19x | 720/827 | 75.7/76.7 | 4.196/3.718 | **1.13x** | 2.41/2.35 |
| 3 | 2 | 12 | 12/12 | 2821 | 4.121/2.971 | 1.39x | 718/980 | 75.2/77.6 | 5.409/4.218 | **1.28x** | 2.47/2.39 |
| 4 | 3 | 12 | 12/12 | 3598 | 5.234/2.939 | 1.78x | 715/1283 | 74.5/80.5 | 6.842/4.430 | **1.54x** | 2.51/2.40 |
| 5 | 4 | 12 | 12/12 | 4356 | 6.333/3.001 | 2.11x | 710/1630 | 74.1/95.0 | 8.108/4.415 | **1.84x** | 2.58/2.45 |

Per conversation, the turn-5 end-to-end speedup ranges from 1.30x to 3.49x (median 1.58x, mean 1.92x); the table's 1.84x is the ratio of the mean turn times.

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

