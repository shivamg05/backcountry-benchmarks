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
from statistics import mean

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


def _f(v, digits=2):
    return "-" if v is None else f"{v:.{digits}f}"


def _x(v):
    return "-" if v is None else f"{v:.2f}x"


def markdown(summary: dict) -> str:
    lines = ["# Backcountry vs Control", "",
             f"Generated {summary['generated']}. Each pair: the same request, seed and settings, run in a fresh "
             "process per arm (Control: BACKCOUNTRY_OFF=1), arm order alternating by block. Only pairs whose "
             "Backcountry arm was verified active (and Control verified off) are counted.", ""]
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
    summary = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "models": per, "chart": chart,
               "headlines": [m["headline"]["text"] for m in per if m["headline"]]}
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    (results_dir / "summary.md").write_text(markdown(summary))
    return summary
