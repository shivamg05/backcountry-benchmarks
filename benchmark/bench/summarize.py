"""Pair the two arms' measurements and summarize: results/summary.json and results/summary.md.

A pair is one job measured in both arms of the same block. It counts only when both arms passed
the activation check (Backcountry active, Control untouched); for each job the newest counted pair
is used. Per size: means per arm, speedups as the ratio of the means (and the geometric mean of the
per-pair ratios), exact-match count, and the fraction of replies that stopped at the length limit.
Standard library only.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from statistics import mean, median

from .config import MODELS

DROP = {"output_text", "app"}

# per kind: (metric, label, higher is better)
METRICS = {
    "llm": [("decode_tps", "decode tok/s", True), ("prefill_tps", "prefill tok/s", True),
            ("ttft_s", "TTFT s", False), ("total_s", "end-to-end s", False), ("peak_mem_gb", "peak GB", False)],
    "image": [("latency_s", "latency s", False), ("images_per_min", "images/min", True),
              ("peak_mem_gb", "peak GB", False)],
    "asr": [("latency_s", "latency s", False), ("realtime_factor", "realtime factor", True),
            ("peak_mem_gb", "peak GB", False)],
}
METRICS["vlm"] = METRICS["llm"]
# the metric each kind's headline speedup is read from, and the chart's
HEADLINE = {"llm": ("decode_tps", "decode speed"), "vlm": ("decode_tps", "decode speed (turn 2)"),
            "image": ("images_per_min", "images per minute"), "asr": ("realtime_factor", "realtime factor")}


def read_jsonl(path: Path) -> list[dict]:
    out = []
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass   # a line cut short by a crash
    return out


def _ratio(new, old, higher_better):
    if new is None or old is None or not new or not old:
        return None
    return new / old if higher_better else old / new


def outputs_match(kind: str, c: dict, b: dict) -> bool:
    same = c.get("output_sha256") == b.get("output_sha256") and c.get("output_sha256") is not None
    if kind == "vlm":
        same = same and c.get("output_sha256_turn1") == b.get("output_sha256_turn1")
    return same


def pair_records(model: str, block: dict, measurements: dict, verdicts: dict, run_ids: dict) -> list[dict]:
    """measurements: {arm: {job_id: record}}; verdicts: {arm: activation verdict}."""
    kind = MODELS[model].kind
    valid = verdicts["control"]["ok"] and verdicts["backcountry"]["ok"]
    out = []
    for job in block["jobs"]:
        c = measurements["control"].get(job["job_id"])
        b = measurements["backcountry"].get(job["job_id"])
        if c is None or b is None:
            continue
        cm, bm = c["metrics"], b["metrics"]
        speed = {name: _ratio(bm.get(name), cm.get(name), hb) for name, _, hb in METRICS[kind]
                 if name != "peak_mem_gb"}
        out.append({
            "kind": "pair", "model": model, "job_id": job["job_id"], "size": block["size"],
            "block_id": block["block_id"], "order": block["order"], "run_ids": run_ids,
            "valid": valid, "activation": {arm: verdicts[arm] for arm in verdicts},
            "exact_match": outputs_match(kind, cm, bm),
            "control": {k: v for k, v in cm.items() if k not in DROP},
            "backcountry": {k: v for k, v in bm.items() if k not in DROP},
            "speedup": speed, "time": time.time(),
        })
    return out


def _mean(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return mean(values) if values else None


def _geomean(values):
    values = [v for v in values if isinstance(v, (int, float)) and v > 0]
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else None


def summarize_model(model: str, records: list[dict]) -> dict:
    spec = MODELS[model]
    kind = spec.kind
    pairs = [r for r in records if r.get("kind") == "pair"]
    latest = {}
    for p in pairs:
        if p.get("valid"):
            latest[p["job_id"]] = p
    rejected = sorted({p["job_id"] for p in pairs if not p.get("valid")} - set(latest))
    sizes = {}
    for p in latest.values():
        sizes.setdefault(p["size"], []).append(p)
    rows = []
    for size in sorted(sizes):
        ps = sizes[size]
        row = {"size": size, "n": len(ps), "exact": sum(p["exact_match"] for p in ps)}
        for arm in ("control", "backcountry"):
            row[arm] = {name: _mean(p[arm].get(name) for p in ps) for name, _, _ in METRICS[kind]}
            if kind in ("llm", "vlm"):
                row[arm]["generated_tokens"] = _mean(p[arm].get("generated_tokens") for p in ps)
                row[arm]["length_finish"] = sum(p[arm].get("finish_reason") == "length" for p in ps) / len(ps)
        row["speedup"] = {name: _ratio(row["backcountry"][name], row["control"][name], hb)
                          for name, _, hb in METRICS[kind] if name != "peak_mem_gb"}
        row["speedup_geomean"] = {name: _geomean(p["speedup"].get(name) for p in ps)
                                  for name, _, hb in METRICS[kind] if name != "peak_mem_gb"}
        rows.append(row)
    metric, what = HEADLINE[kind]
    best = max((r for r in rows if r["speedup"].get(metric)), key=lambda r: r["speedup"][metric], default=None)
    headline = None
    if best:
        headline = {"speedup": round(best["speedup"][metric], 4), "metric": metric, "size": best["size"],
                    "text": f"Up to {best['speedup'][metric]:.2f}x {what} ({spec.label}, {best['size']} {spec.size_unit})"}
    return {"model": model, "label": spec.label, "kind": kind, "size_unit": spec.size_unit,
            "pairs_used": len(latest), "pairs_rejected": rejected, "all_exact": all(p["exact_match"] for p in latest.values()),
            "rows": rows, "headline": headline}


MULTITURN_RAW = "lfm3-vl-multiturn_raw.jsonl"   # written by run_lfm3_multiturn.py


def summarize_multiturn(records: list[dict]) -> dict | None:
    """LFM3-VL multi-turn pairs (one per conversation and turn): per-turn means, ratio-of-means speedups."""
    if not records:
        return None
    turns = []
    for t in sorted({r["turn"] for r in records}):
        ps = [r for r in records if r["turn"] == t]
        row = {"turn": t, "prior_images": t - 1, "n": len(ps), "exact": sum(p["exact_match"] for p in ps)}
        for arm in ("control", "backcountry"):
            row[arm] = {k: _mean(p[arm].get(k) for p in ps) for k in
                        ("prompt_tokens", "generated_tokens", "ttft_s", "prefill_tps", "decode_tps", "total_s", "peak_mem_gb")}
        c, b = row["control"], row["backcountry"]
        row["speedup"] = {"ttft_s": _ratio(b["ttft_s"], c["ttft_s"], False), "prefill_tps": _ratio(b["prefill_tps"], c["prefill_tps"], True),
                          "decode_tps": _ratio(b["decode_tps"], c["decode_tps"], True), "total_s": _ratio(b["total_s"], c["total_s"], False)}
        per = sorted(p["control"]["total_s"] / p["backcountry"]["total_s"] for p in ps if p["backcountry"]["total_s"])
        row["per_conversation_total_speedup"] = {"min": per[0], "median": median(per), "mean": mean(per), "max": per[-1],
                                                 "geomean": _geomean(per)} if per else None
        turns.append(row)
    best = max((r for r in turns if r["speedup"]["total_s"]), key=lambda r: r["speedup"]["total_s"], default=None)
    headline = None
    if best:
        s = best["speedup"]
        headline = {"speedup": round(s["total_s"], 4), "metric": "total_s", "turn": best["turn"],
                    "text": f"Up to {s['total_s']:.2f}x end-to-end and {s['ttft_s']:.2f}x TTFT per turn "
                            f"(LFM3-VL multi-turn, turn {best['turn']} with {best['prior_images']} earlier images in the history)"}
    return {"model": "lfm3-vl-multiturn", "label": "LFM3-VL multi-turn", "conversations": len({r["conv_id"] for r in records}),
            "all_exact": all(r["exact_match"] for r in records), "turns": turns, "headline": headline}


def _multiturn_markdown(mt: dict) -> list[str]:
    lines = ["## LFM3-VL multi-turn", "",
             f"{mt['conversations']} {len(mt['turns'])}-turn visual conversations from `run_lfm3_multiturn.py`. Each turn adds a new image "
             "and the whole history (earlier images, questions and replies) is sent again"
             + (f"; replies are capped at {mt['max_tokens']} tokens. " if mt.get("max_tokens") else ". ") +
             "Both arms run each conversation in a fresh process, arm order alternating by block of conversations. "
             "Speedups are the ratio of the means, as in the tables above; end-to-end is the whole turn, request to last token.", "",
             "| turn | earlier images | n | exact | prompt tok | TTFT s C/B | TTFT speedup | prefill tok/s C/B "
             "| decode tok/s C/B | turn s C/B | end-to-end speedup | peak GB C/B |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in mt["turns"]:
        c, b, s = r["control"], r["backcountry"], r["speedup"]
        lines.append(f"| {r['turn']} | {r['prior_images']} | {r['n']} | {r['exact']}/{r['n']} | {c['prompt_tokens']:.0f} "
                     f"| {_f(c['ttft_s'], 3)}/{_f(b['ttft_s'], 3)} | {_x(s['ttft_s'])} | {_f(c['prefill_tps'], 0)}/{_f(b['prefill_tps'], 0)} "
                     f"| {_f(c['decode_tps'], 1)}/{_f(b['decode_tps'], 1)} | {_f(c['total_s'], 3)}/{_f(b['total_s'], 3)} "
                     f"| **{_x(s['total_s'])}** | {_f(c['peak_mem_gb'])}/{_f(b['peak_mem_gb'])} |")
    last = mt["turns"][-1]
    pc = last["per_conversation_total_speedup"]
    if pc:
        lines += ["", f"Per conversation, the turn-{last['turn']} end-to-end speedup ranges from {pc['min']:.2f}x to {pc['max']:.2f}x "
                      f"(median {pc['median']:.2f}x, mean {pc['mean']:.2f}x); the table's {_x(last['speedup']['total_s'])} "
                      "is the ratio of the mean turn times."]
    if not mt["all_exact"]:
        lines += ["", "_Note: some replies differ between arms (see `exact` and the raw JSONL)._"]
    return lines + [""]


def _f(v, digits=2):
    return "-" if v is None else f"{v:.{digits}f}"


def _x(v):
    return "-" if v is None else f"{v:.2f}x"


def markdown(summary: dict) -> str:
    lines = ["# Backcountry vs Control", "",
             f"Generated {summary['generated']}. Each pair: the same request, seed and settings, run in a fresh "
             "process per arm (Control: BACKCOUNTRY_OFF=1), arm order alternating by block. Only pairs whose "
             "Backcountry arm was verified active (and Control verified off) are counted.", "",
             "**Key:** **C** = Control (the stock path, `BACKCOUNTRY_OFF=1`), **B** = Backcountry; a `C/B` column "
             "shows Control first, then Backcountry. A speedup is Backcountry over Control (higher is better), "
             "worked out from the mean of each arm. **n** = pairs counted; **exact** = pairs whose outputs were "
             "byte-identical in both arms; **length-stop** = share of replies that hit the token limit; **TTFT** = "
             "time to first token; **end-to-end** = request to the last token (or finished image / transcript); "
             "**peak GB** = peak memory.", ""]
    if summary["headlines"]:
        lines += ["## Headlines", ""] + [f"- {h}" for h in summary["headlines"]] + [""]
    for m in summary["models"]:
        lines += [f"## {m['label']}", ""]
        if not m["rows"]:
            lines += ["No verified pairs yet.", ""]
            continue
        kind = m["kind"]
        if kind in ("llm", "vlm"):
            lines += ["| max tokens | n | exact | length-stop C/B | decode tok/s C | decode tok/s B | decode speedup "
                      "| prefill speedup | TTFT s C/B | end-to-end speedup | peak GB C/B |",
                      "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for r in m["rows"]:
                c, b, s = r["control"], r["backcountry"], r["speedup"]
                lines.append(f"| {r['size']} | {r['n']} | {r['exact']}/{r['n']} | {c['length_finish']:.0%}/{b['length_finish']:.0%} "
                             f"| {_f(c['decode_tps'])} | {_f(b['decode_tps'])} | **{_x(s['decode_tps'])}** "
                             f"| {_x(s['prefill_tps'])} | {_f(c['ttft_s'], 3)}/{_f(b['ttft_s'], 3)} | {_x(s['total_s'])} "
                             f"| {_f(c['peak_mem_gb'])}/{_f(b['peak_mem_gb'])} |")
        elif kind == "image":
            lines += ["| size px | n | exact | latency s C | latency s B | images/min C | images/min B | speedup | peak GB C/B |",
                      "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for r in m["rows"]:
                c, b, s = r["control"], r["backcountry"], r["speedup"]
                lines.append(f"| {r['size']} | {r['n']} | {r['exact']}/{r['n']} | {_f(c['latency_s'], 3)} | {_f(b['latency_s'], 3)} "
                             f"| {_f(c['images_per_min'])} | {_f(b['images_per_min'])} | **{_x(s['images_per_min'])}** "
                             f"| {_f(c['peak_mem_gb'])}/{_f(b['peak_mem_gb'])} |")
        else:
            lines += ["| audio s | n | exact | latency s C | latency s B | realtime C | realtime B | speedup | peak GB C/B |",
                      "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for r in m["rows"]:
                c, b, s = r["control"], r["backcountry"], r["speedup"]
                lines.append(f"| {r['size']} | {r['n']} | {r['exact']}/{r['n']} | {_f(c['latency_s'], 3)} | {_f(b['latency_s'], 3)} "
                             f"| {_f(c['realtime_factor'], 1)}x | {_f(b['realtime_factor'], 1)}x | **{_x(s['realtime_factor'])}** "
                             f"| {_f(c['peak_mem_gb'])}/{_f(b['peak_mem_gb'])} |")
        notes = []
        if not m["all_exact"]:
            notes.append("some outputs differ between arms (see `exact` and the raw JSONL)")
        if m["pairs_rejected"]:
            notes.append(f"{len(m['pairs_rejected'])} jobs have only pairs that failed the activation check")
        lines += [""] + [f"_Note: {n}._" for n in notes] + ([""] if notes else [])
        if kind == "vlm":
            lines += ["Each request is turn 2 of a two-image conversation (turn 1: one image, reply up to 128 tokens); "
                      "turn 2 adds a second image and is the one timed. For longer conversations see LFM3-VL multi-turn below.", ""]
            if summary.get("lfm3_vl_multiturn"):
                lines += _multiturn_markdown(summary["lfm3_vl_multiturn"])
    if summary.get("lfm3_vl_multiturn") and not any(m["kind"] == "vlm" for m in summary["models"]):
        lines += _multiturn_markdown(summary["lfm3_vl_multiturn"])
    return "\n".join(lines) + "\n"


def summarize(results_dir: Path, models: list[str] | None = None) -> dict:
    models = models or [m for m in MODELS if (results_dir / f"{m}_raw.jsonl").is_file()]
    per = [summarize_model(m, read_jsonl(results_dir / f"{m}_raw.jsonl")) for m in models]
    chart = []
    for m in per:
        metric, what = HEADLINE[m["kind"]]
        for r in m["rows"]:
            chart.append({"model": m["label"], "size": r["size"], "size_unit": m["size_unit"], "metric": metric,
                          "control": r["control"].get(metric), "backcountry": r["backcountry"].get(metric),
                          "speedup": r["speedup"].get(metric), "end_to_end_speedup":
                          r["speedup"].get("total_s") or r["speedup"].get("latency_s"), "exact": f"{r['exact']}/{r['n']}"})
    headlines = []
    multiturn = summarize_multiturn(read_jsonl(results_dir / MULTITURN_RAW))
    driver_summary = results_dir / "lfm3-vl-multiturn_summary.json"   # the driver's own summary records max_tokens
    if multiturn and driver_summary.is_file():
        multiturn["max_tokens"] = json.loads(driver_summary.read_text()).get("max_tokens")
    for m in per:
        if m["headline"]:
            headlines.append(m["headline"]["text"])
        if m["kind"] == "vlm" and multiturn and multiturn["headline"]:
            headlines.append(multiturn["headline"]["text"])
    if multiturn and multiturn["headline"] and multiturn["headline"]["text"] not in headlines:
        headlines.append(multiturn["headline"]["text"])
    summary = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "models": per, "chart": chart, "headlines": headlines}
    if multiturn:
        summary["lfm3_vl_multiturn"] = multiturn
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    (results_dir / "summary.md").write_text(markdown(summary))
    return summary
