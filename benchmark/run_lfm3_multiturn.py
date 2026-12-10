#!/usr/bin/env python3
"""Multi-turn image-depth benchmark for LFM3-VL (Turn 2, 3, 4, 5).

Runs 12 5-turn visual conversations (each turn adds a new image from lfm3-vl/images/)
through Control (BACKCOUNTRY_OFF=1) and Backcountry in fresh alternating subprocesses,
measuring TTFT, total turn latency, decode tok/s, and effective tok/s at Turn 2..5
where LFM3-VL's prefix-reusing prefill + conversation-lookup speculative decoding shine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import cooling  # noqa: E402

IMAGES = [
    "images/times_square.jpg",
    "images/alps_panorama.jpg",
    "images/monstera.jpg",
    "images/burger.jpg",
    "images/times_square_512.jpg",
    "images/alps_panorama_512.jpg",
    "images/monstera_512.jpg",
    "images/burger_512.jpg",
]

# 12 distinct 5-turn visual conversations (each turn adds a new image; concise 256-token replies).
CONVERSATIONS = [
    {
        "id": f"conv-{i+1:02d}",
        "seed": 9000 + i,
        "turns": [
            {"image": IMAGES[(i + 0) % 8], "text": "Summarize the main subject, setting, and lighting in this image in 3-4 sentences."},
            {"image": IMAGES[(i + 1) % 8], "text": "Now look at this second image. Compare its color palette, composition, and mood against the first image."},
            {"image": IMAGES[(i + 2) % 8], "text": "Here is a third image. Describe the key visual details and explain how it fits or contrasts with the previous two."},
            {"image": IMAGES[(i + 3) % 8], "text": "Examine this fourth image carefully. List the standout textures and elements, and rank all four images so far by visual complexity."},
            {"image": IMAGES[(i + 4) % 8], "text": "Finally, analyze this fifth image and give a concise synthesis comparing all five images in this conversation."},
        ],
    }
    for i in range(12)
]


def run_worker_main(spec_path: str) -> None:
    import mlx.core as mx
    import numpy as np

    spec = json.loads(Path(spec_path).read_text())
    app_dir = Path(spec["app_dir"])
    sys.path.insert(0, str(app_dir))
    import chat  # type: ignore

    t_load = time.perf_counter()
    vc = chat.VisionChat(max_tokens=spec["max_tokens"], enable_thinking=False)
    load_s = time.perf_counter() - t_load

    # 1 untimed warm-up (2 quick turns so both turn-1 and turn-2 paths are warm)
    vc.reset()
    mx.random.seed(12345)
    for _ in vc.send("Briefly name what is in this image.", image=str(app_dir / IMAGES[0])):
        pass
    for _ in vc.send("And what is in this second image?", image=str(app_dir / IMAGES[1])):
        pass

    results = []
    for conv in spec["conversations"]:
        vc.reset()
        random.seed(conv["seed"])
        np.random.seed(conv["seed"])
        mx.random.seed(conv["seed"])
        turn_records = []
        for t_idx, turn in enumerate(conv["turns"], start=1):
            mx.reset_peak_memory()
            img_path = str(app_dir / turn["image"])
            chunks = list(vc.send(turn["text"], image=img_path))
            reply = "".join(chunks)
            s = vc.last_stats
            turn_records.append({
                "turn": t_idx,
                "prompt_tokens": int(s.prompt_tokens),
                "cached_tokens": int(s.cached_tokens),
                "generated_tokens": int(s.generation_tokens),
                "ttft_s": round(float(s.time_to_first_token), 4),
                "prefill_tps": round(float(s.prompt_tps), 2),
                "decode_tps": round(float(s.generation_tps), 2),
                "total_s": round(float(s.total_time), 4),
                "peak_mem_gb": round(float(s.peak_memory_gb), 3),
                "finish_reason": s.finish_reason,
                "sha256": hashlib.sha256(reply.encode("utf-8")).hexdigest(),
                "reply_len": len(reply),
            })
        results.append({"conv_id": conv["id"], "turns": turn_records})
    Path(spec["out_path"]).write_text(json.dumps({"load_s": round(load_s, 3), "results": results}, indent=2))


def run_arm(python_bin: str, app_dir: Path, work_dir: Path, arm: str, convs: list[dict], max_tokens: int) -> tuple[dict, str, float]:
    tag = f"{convs[0]['id']}_{arm}_{int(time.time())}"
    spec_path = work_dir / f"{tag}_spec.json"
    out_path = work_dir / f"{tag}_out.json"
    spec_path.write_text(json.dumps({
        "app_dir": str(app_dir),
        "conversations": convs,
        "max_tokens": max_tokens,
        "out_path": str(out_path),
    }))
    env = dict(os.environ)
    env.pop("BACKCOUNTRY_OFF", None)
    if arm == "control":
        env["BACKCOUNTRY_OFF"] = "1"
    env.update(HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [python_bin, str(Path(__file__).resolve()), "--worker", str(spec_path)],
        cwd=str(app_dir), env=env, capture_output=True, text=True,
    )
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Worker failed ({arm}, rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    return json.loads(out_path.read_text()), proc.stderr + proc.stdout, wall_s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--app-dir", type=Path, default=Path(__file__).resolve().parent.parent / "lfm3-vl")
    ap.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "backcountry-results")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--conversations", type=int, default=12)
    ap.add_argument("--block-size", type=int, default=2)
    ap.add_argument("--cooldown", default="auto")
    args = ap.parse_args()

    if args.worker:
        run_worker_main(args.worker)
        return

    args.results_dir.mkdir(parents=True, exist_ok=True)
    work_dir = args.results_dir / "work" / "lfm3-vl-multiturn"
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.results_dir / "lfm3-vl-multiturn_raw.jsonl"
    if raw_path.exists():
        raw_path.unlink()

    say = lambda m="": print(m, flush=True)
    cooler = cooling.AutoCooler(say) if args.cooldown == "auto" else None
    if cooler:
        cooler.calibrate()

    convs = CONVERSATIONS[: args.conversations]
    blocks = [convs[i : i + args.block_size] for i in range(0, len(convs), args.block_size)]
    all_pairs = []
    ran = False
    last_wall = 0.0

    for bi, blk in enumerate(blocks):
        order = ("control", "backcountry") if bi % 2 == 0 else ("backcountry", "control")
        arm_out = {}
        for arm in order:
            if ran:
                if cooler:
                    cooler.rest_after(last_wall)
                else:
                    time.sleep(float(args.cooldown))
            ran = True
            say(f"[{arm:<11}] block {bi+1}/{len(blocks)} ({blk[0]['id']}..{blk[-1]['id']})")
            data, logs, wall_s = run_arm(args.python, args.app_dir, work_dir, arm, blk, args.max_tokens)
            last_wall = wall_s
            banner = "backcountry: VisionChat.send runs a faster version" in logs
            if arm == "backcountry" and not banner:
                raise RuntimeError(f"Backcountry banner missing!\n{logs}")
            if arm == "control" and banner:
                raise RuntimeError(f"Control unexpectedly activated Backcountry!\n{logs}")
            arm_out[arm] = {r["conv_id"]: r["turns"] for r in data["results"]}

        for conv in blk:
            cid = conv["id"]
            for ct, bt in zip(arm_out["control"][cid], arm_out["backcountry"][cid]):
                pair = {
                    "conv_id": cid,
                    "turn": ct["turn"],
                    "exact_match": ct["sha256"] == bt["sha256"],
                    "control": ct,
                    "backcountry": bt,
                    "ttft_speedup": round(ct["ttft_s"] / bt["ttft_s"], 3) if bt["ttft_s"] > 0 else None,
                    "total_speedup": round(ct["total_s"] / bt["total_s"], 3) if bt["total_s"] > 0 else None,
                }
                all_pairs.append(pair)
                with open(raw_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(pair) + "\n")
        t5 = [p for p in all_pairs if p["turn"] == 5]
        say(f"  block {bi+1} done | turn-5 running mean: TTFT {statistics.mean(p['control']['ttft_s'] for p in t5):.2f}s->{statistics.mean(p['backcountry']['ttft_s'] for p in t5):.2f}s "
            f"| total {statistics.mean(p['control']['total_s'] for p in t5):.2f}s->{statistics.mean(p['backcountry']['total_s'] for p in t5):.2f}s "
            f"({statistics.mean(p['control']['total_s'] for p in t5)/statistics.mean(p['backcountry']['total_s'] for p in t5):.2f}x)")

    summary = {"model": "lfm3-vl-multiturn", "max_tokens": args.max_tokens, "conversations": len(convs), "turns": {}}
    lines = ["# LFM3-VL Multi-Turn Image Depth Benchmark", "",
             "| Turn | Prior Images | Avg Prompt Tok | Exact | Control TTFT | Backcountry TTFT | TTFT Speedup | Control Total | Backcountry Total | Total Speedup |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for t in (2, 3, 4, 5):
        ps = [p for p in all_pairs if p["turn"] == t]
        ex = sum(1 for p in ps if p["exact_match"])
        pt = statistics.mean(p["control"]["prompt_tokens"] for p in ps)
        ct = statistics.mean(p["control"]["ttft_s"] for p in ps)
        bt = statistics.mean(p["backcountry"]["ttft_s"] for p in ps)
        ctot = statistics.mean(p["control"]["total_s"] for p in ps)
        btot = statistics.mean(p["backcountry"]["total_s"] for p in ps)
        summary["turns"][str(t)] = {
            "n": len(ps), "exact": ex, "avg_prompt_tokens": round(pt, 1),
            "control_ttft_s": round(ct, 3), "backcountry_ttft_s": round(bt, 3), "ttft_speedup": round(ct / bt, 3),
            "control_total_s": round(ctot, 3), "backcountry_total_s": round(btot, 3), "total_speedup": round(ctot / btot, 3),
        }
        lines.append(f"| Turn {t} | {t-1} | {pt:.0f} | {ex}/{len(ps)} | {ct:.2f}s | {bt:.2f}s | **{ct/bt:.2f}x** | {ctot:.2f}s | {btot:.2f}s | **{ctot/btot:.2f}x** |")
    (args.results_dir / "lfm3-vl-multiturn_summary.json").write_text(json.dumps(summary, indent=2))
    (args.results_dir / "lfm3-vl-multiturn_summary.md").write_text("\n".join(lines) + "\n")
    say("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
