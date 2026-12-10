"""Jobs (one request each) and blocks (the jobs one pair of arm subprocesses runs), from the prompt files.

A block holds up to --block-size jobs of one size. Each block runs once per arm, each arm in a fresh
process; blocks alternate which arm goes first (block 0 Control first, block 1 Backcountry first, ...
counted across the whole model), so with two blocks per size every size gets one of each order and
slow thermal drift cancels instead of favouring one arm. Standard library only.
"""
from __future__ import annotations

import json
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import LFM_IMAGES, MODELS, PROMPTS_DIR


@dataclass
class Job:
    job_id: str
    model: str
    size: int
    index: int
    seed: int
    payload: dict


@dataclass
class Block:
    block_id: str
    model: str
    size: int
    order: tuple[str, str]
    jobs: list[Job] = field(default_factory=list)

    def to_json(self) -> dict:
        return {"block_id": self.block_id, "model": self.model, "size": self.size, "order": list(self.order),
                "jobs": [asdict(j) for j in self.jobs]}


def stable_seed(text: str) -> int:
    return zlib.crc32(text.encode()) & 0x7FFFFFFF


def _load(name: str) -> dict:
    return json.loads((PROMPTS_DIR / name).read_text())


def _bucket(buckets: dict, size: int) -> tuple[str, list]:
    """The prompt bucket for a requested length: its own, else the nearest one (a custom --lengths value)."""
    if str(size) in buckets:
        return str(size), buckets[str(size)]
    key = min(buckets, key=lambda k: (abs(int(k) - size), -int(k)))
    return key, buckets[key]


def _need(items: list, n: int, what: str) -> list:
    if len(items) < n:
        raise SystemExit(f"{what}: {len(items)} prompts available, --prompts-per-size asks for {n}")
    return items[:n]


def build_jobs(model: str, settings: dict) -> list[Job]:
    spec = MODELS[model]
    n = settings["prompts_per_size"]
    jobs: list[Job] = []
    if spec.kind == "llm":
        buckets = _load(spec.prompts_file)["buckets"]
        for size in settings["lengths"]:
            key, items = _bucket(buckets, size)
            for i, p in enumerate(_need(items, n, f"{spec.prompts_file} bucket {key}")):
                job_id = f"{model}:{size}:{p['id']}"
                jobs.append(Job(job_id, model, size, i, stable_seed(job_id),
                                {"prompt_id": p["id"], "prompt_bucket": int(key), "domain": p.get("domain"),
                                 "prompt": p["prompt"], "max_tokens": size}))
    elif spec.kind == "vlm":
        doc = _load(spec.prompts_file)
        image_dir = (PROMPTS_DIR / doc.get("image_dir", str(LFM_IMAGES))).resolve()
        for size in settings["lengths"]:
            key, items = _bucket(doc["buckets"], size)
            for i, p in enumerate(_need(items, n, f"{spec.prompts_file} bucket {key}")):
                job_id = f"{model}:{size}:{p['id']}"
                jobs.append(Job(job_id, model, size, i, stable_seed(job_id), {
                    "prompt_id": p["id"], "prompt_bucket": int(key), "max_tokens": size,
                    "turn1_max_tokens": settings["vlm_turn1_tokens"],
                    "turn1": {"image": str(image_dir / p["turn1"]["image"]), "question": p["turn1"]["question"]},
                    "turn2": {"image": str(image_dir / p["turn2"]["image"]), "question": p["turn2"]["question"]},
                }))
    elif spec.kind == "image":
        prompts = _need(_load(spec.prompts_file)["prompts"], n, spec.prompts_file)
        for size in settings["flux_sizes"]:
            for i, p in enumerate(prompts):
                job_id = f"{model}:{size}:{p['id']}"
                jobs.append(Job(job_id, model, size, i, int(p["seed"]),
                                {"prompt_id": p["id"], "prompt": p["prompt"], "size": size, "seed": int(p["seed"])}))
    elif spec.kind == "asr":
        durations = _load(spec.prompts_file)["durations"]
        audio_dir = settings.get("whisper_audio_dir")
        for d in settings["whisper_durations"]:
            entries = durations.get(str(d), [])
            for i in range(n):
                entry = entries[i] if i < len(entries) else None
                clip_id = entry["id"] if entry else f"a{d}-{i + 1:02d}"
                job_id = f"{model}:{d}:{clip_id}"
                jobs.append(Job(job_id, model, d, i, stable_seed(job_id),
                                {"clip_id": clip_id, "duration_s": d, "clip_index": i, "entry": entry,
                                 "audio_dir": audio_dir}))
    return jobs


def build_blocks(model: str, settings: dict) -> list[Block]:
    jobs = build_jobs(model, settings)
    size_of = settings["block_size"]
    blocks: list[Block] = []
    sizes = sorted({j.size for j in jobs}, key=[j.size for j in jobs].index)
    for size in sizes:
        mine = [j for j in jobs if j.size == size]
        for k in range(0, len(mine), size_of):
            index = len(blocks)
            order = ("control", "backcountry") if index % 2 == 0 else ("backcountry", "control")
            blocks.append(Block(f"{size}-b{k // size_of + 1}", model, size, order, mine[k:k + size_of]))
    return blocks


def describe(blocks: list[Block]) -> list[str]:
    lines = []
    for b in blocks:
        first, second = ("C", "B") if b.order[0] == "control" else ("B", "C")
        lines.append(f"  block {b.block_id:<10} {len(b.jobs):>2} jobs  order {first}->{second}  "
                     f"[{b.jobs[0].job_id.split(':', 2)[2]} .. {b.jobs[-1].job_id.split(':', 2)[2]}]")
    return lines


def write_block(path: Path, block: Block) -> None:
    path.write_text(json.dumps(block.to_json(), indent=1))
