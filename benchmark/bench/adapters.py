"""One adapter per app: load it the way the app loads itself, warm it up, run one request.

Every adapter calls the app's own @backcountry.tune function exactly as the app does (no app file is
modified, no sampler or EOS handling is changed). Both arms run this same code; only the environment
differs (BACKCOUNTRY_OFF=1 in Control). Before each request: the app's own reset(), then
mx.random.seed / numpy / random seeded with the job's seed, then the peak-memory counter reset.

Timing is taken by the harness around the call, identically for both arms (the apps' own stats are
kept too, under "app"):
  ttft_s       call -> first non-empty streamed text
  total_s      call -> reply complete (generator exhausted / call returned)
  decode_tps   (generated_tokens - 1) / (total_s - ttft_s)
  prefill_tps  prefilled_tokens / ttft_s
  peak_mem_gb  mx.get_peak_memory() after the request (reset before it)
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import random
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from .config import MODELS, find_whisper_engine


def seed_all(seed: int) -> None:
    mx.random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    random.seed(seed)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _import_app(app_dir: Path, module: str):
    sys.path.insert(0, str(app_dir))
    mod = importlib.import_module(module)
    where = Path(mod.__file__).resolve()
    if not str(where).startswith(str(app_dir.resolve())):
        raise RuntimeError(f"imported {module} from {where}, not from {app_dir}: another module shadows the app")
    return mod


def llm_record(*, prompt_tokens, prefilled_tokens, generated_tokens, finish_reason, t_first, t_total,
               text, max_tokens, app) -> dict:
    ttft = t_first if t_first is not None else t_total
    window = t_total - ttft
    return {
        "prompt_tokens": prompt_tokens,
        "prefilled_tokens": prefilled_tokens,
        "generated_tokens": generated_tokens,
        "max_tokens": max_tokens,
        "finish_reason": finish_reason,
        "ttft_s": round(ttft, 6),
        "prefill_tps": round(prefilled_tokens / ttft, 3) if ttft > 0 and prefilled_tokens else None,
        "decode_tps": round((generated_tokens - 1) / window, 3) if generated_tokens > 1 and window > 0 else None,
        "total_s": round(t_total, 6),
        "peak_mem_gb": round(mx.get_peak_memory() / 1e9, 4),
        "output_sha256": sha256_text(text),
        "output_chars": len(text),
        "output_text": text,
        "app": app,
    }


class Adapter:
    kind = "llm"
    calls_per_job = 1
    warmup_calls = 1

    def __init__(self, spec: dict):
        self.spec = spec
        self.model_spec = MODELS[spec["model"]]
        self.settings = spec["settings"]
        self.size = spec["block"]["size"]

    def load(self) -> None:
        raise NotImplementedError

    def tuned_function(self):
        raise NotImplementedError

    def warmup(self) -> dict:
        raise NotImplementedError

    def run(self, job: dict) -> dict:
        raise NotImplementedError

    def describe(self) -> dict:
        return {}


# ---------------------------------------------------------------------------------------------------
# text LLMs
# ---------------------------------------------------------------------------------------------------
WARMUP_PROMPT = "In three sentences, explain what a hash table is and why lookups are fast."
WARMUP_SEED = 1234


class _TextLLM(Adapter):
    def warmup(self) -> dict:
        record = self.request(WARMUP_PROMPT, self.settings["warmup_tokens"], WARMUP_SEED)
        self.set_max_tokens(self.size)
        record.pop("output_text", None)
        return record

    def run(self, job: dict) -> dict:
        p = job["payload"]
        return self.request(p["prompt"], p["max_tokens"], job["seed"])

    def set_max_tokens(self, n: int) -> None:
        raise NotImplementedError

    def request(self, prompt: str, max_tokens: int, seed: int) -> dict:
        raise NotImplementedError


class QwenAdapter(_TextLLM):
    """qwen3-8b-12h-drafter/chat.py: ChatSession(model, system, thinking=False, max_tokens=L).send(text, on_text)."""

    def load(self):
        self.m = _import_app(self.model_spec.app_dir, "chat")
        self.chat = self.m.ChatSession(self.m.MODEL, self.m.SYSTEM_PROMPT, thinking=False, max_tokens=self.size)

    def tuned_function(self):
        return self.m.ChatSession.__dict__["send"]

    def set_max_tokens(self, n):
        self.chat.max_tokens = n

    def request(self, prompt, max_tokens, seed):
        self.set_max_tokens(max_tokens)
        self.chat.reset()
        seed_all(seed)
        mx.reset_peak_memory()
        first = []

        def on_text(chunk, is_thinking):
            if chunk and not first:
                first.append(time.perf_counter())
        t0 = time.perf_counter()
        reply, stats = self.chat.send(prompt, on_text=on_text)
        t1 = time.perf_counter()
        return llm_record(
            prompt_tokens=stats["prompt_tokens"], prefilled_tokens=stats["prefilled_tokens"],
            generated_tokens=stats["generated_tokens"], finish_reason=stats["finish_reason"],
            t_first=(first[0] - t0) if first else None, t_total=t1 - t0, text=reply, max_tokens=max_tokens,
            app={k: stats.get(k) for k in ("ttft_s", "gen_tps", "total_s", "peak_mem_gb")})


class BonsaiAdapter(_TextLLM):
    """bonsai-9b/chat.py: ChatSession(model, tokenizer, think=False).send(text) yields (kind, text).

    The app reads its reply budget from the module-level SAMPLING[False]["max_tokens"] (default 2048) on
    every call, and so does the bundle's faster send (it reads the app's globals by name at each call), so
    the budget is set by assigning into that same dict in place. Neither send's source nor the model
    changes, so the loader's source digest and model signature still match (checked by the probe)."""

    def load(self):
        self.m = _import_app(self.model_spec.app_dir, "chat")
        model, tokenizer = self.m.bonsai.load()
        self.chat = self.m.ChatSession(model, tokenizer, think=False)
        self.set_max_tokens(self.size)

    def tuned_function(self):
        return self.m.ChatSession.__dict__["send"]

    def set_max_tokens(self, n):
        self.m.SAMPLING[False]["max_tokens"] = int(n)

    def describe(self):
        return {"sampling": {k: v for k, v in self.m.SAMPLING[False].items()}}

    def request(self, prompt, max_tokens, seed):
        self.set_max_tokens(max_tokens)
        self.chat.reset()
        seed_all(seed)
        mx.reset_peak_memory()
        parts, first = [], None
        t0 = time.perf_counter()
        for kind, text in self.chat.send(prompt):
            if text and first is None:
                first = time.perf_counter()
            if kind == "answer":
                parts.append(text)
        t1 = time.perf_counter()
        s = self.chat.stats
        return llm_record(
            prompt_tokens=s.cached_tokens + s.prompt_tokens, prefilled_tokens=s.prompt_tokens,
            generated_tokens=s.generated_tokens, finish_reason=s.finish_reason or None,
            t_first=(first - t0) if first else None, t_total=t1 - t0, text="".join(parts),
            max_tokens=self.m.SAMPLING[False]["max_tokens"],
            app={"ttft_s": s.ttft, "gen_tps": s.gen_tps, "total_s": s.total})


class GemmaAdapter(_TextLLM):
    """gemma-4-26b/chat.py: Chat(model, tokenizer, max_tokens=L).send(text) yields text chunks."""

    def load(self):
        self.m = _import_app(self.model_spec.app_dir, "chat")
        model, tokenizer = self.m.load(self.m.MODEL)
        self.chat = self.m.Chat(model, tokenizer, self.m.SYSTEM_PROMPT, max_tokens=self.size)

    def tuned_function(self):
        return self.m.Chat.__dict__["send"]

    def set_max_tokens(self, n):
        self.chat.max_tokens = n

    def request(self, prompt, max_tokens, seed):
        self.set_max_tokens(max_tokens)
        self.chat.reset()
        seed_all(seed)
        mx.reset_peak_memory()
        parts, first = [], None
        t0 = time.perf_counter()
        for chunk in self.chat.send(prompt):
            if chunk and first is None:
                first = time.perf_counter()
            parts.append(chunk)
        t1 = time.perf_counter()
        s = self.chat.last_stats
        return llm_record(
            prompt_tokens=s["context_tokens"] - s["gen_tokens"], prefilled_tokens=s["prefill_tokens"],
            generated_tokens=s["gen_tokens"], finish_reason=s["finish_reason"],
            t_first=(first - t0) if first else None, t_total=t1 - t0, text="".join(parts), max_tokens=max_tokens,
            app={"ttft_s": s["ttft"], "gen_tps": s["gen_tps"], "total_s": s["total"], "peak_mem_gb": s["peak_mem_gb"]})


# ---------------------------------------------------------------------------------------------------
# LFM3-VL: two-turn image follow-up
# ---------------------------------------------------------------------------------------------------
class LfmAdapter(Adapter):
    """lfm3-vl/chat.py: VisionChat(model, max_tokens=...).send(text, image=path) yields text chunks.

    Per job: chat.reset(); turn 1 = image A + short question (max_tokens = turn1 budget); turn 2 = a new
    image B + long question (max_tokens = the size). Turn 2 adds an image to a conversation that already
    holds one, which is where the bundle's prefix-reusing prefill and its conversation-lookup speculative
    decoding run (its fast path is only taken on turns that add an image). Turn 2 is the measured request;
    turn 1 is recorded under "turn1"."""

    kind = "vlm"
    calls_per_job = 2
    warmup_calls = 2

    def load(self):
        self.m = _import_app(self.model_spec.app_dir, "chat")
        self.chat = self.m.VisionChat(self.m.MODEL, max_tokens=self.size)

    def tuned_function(self):
        return self.m.VisionChat.__dict__["send"]

    def _turn(self, question, image, max_tokens):
        self.chat.max_tokens = int(max_tokens)
        mx.reset_peak_memory()
        parts, first = [], None
        t0 = time.perf_counter()
        for chunk in self.chat.send(question, image=image):
            if chunk and first is None:
                first = time.perf_counter()
            parts.append(chunk)
        t1 = time.perf_counter()
        s = self.chat.last_stats
        return llm_record(
            prompt_tokens=s.prompt_tokens, prefilled_tokens=s.prompt_tokens - s.cached_tokens,
            generated_tokens=s.generation_tokens, finish_reason=s.finish_reason or None,
            t_first=(first - t0) if first else None, t_total=t1 - t0, text="".join(parts), max_tokens=max_tokens,
            app={"ttft_s": s.time_to_first_token, "prompt_tps": s.prompt_tps, "gen_tps": s.generation_tps,
                 "total_s": s.total_time, "peak_mem_gb": s.peak_memory_gb, "cached_tokens": s.cached_tokens})

    def _conversation(self, turn1, turn2, t1_tokens, t2_tokens, seed):
        self.chat.reset()
        seed_all(seed)
        first = self._turn(turn1["question"], turn1["image"], t1_tokens)
        seed_all(seed + 1)
        second = self._turn(turn2["question"], turn2["image"], t2_tokens)
        second["turn1"] = {k: v for k, v in first.items() if k != "app"} | {"image": Path(turn1["image"]).name}
        second["image"] = Path(turn2["image"]).name
        second["output_sha256_turn1"] = first["output_sha256"]
        return second

    def warmup(self):
        from .config import LFM_IMAGES
        n = self.settings["warmup_tokens"]
        rec = self._conversation({"image": str(LFM_IMAGES / "burger_512.jpg"), "question": "What food is this?"},
                                 {"image": str(LFM_IMAGES / "monstera_512.jpg"), "question": "And what plant is this?"},
                                 min(n, 32), n, WARMUP_SEED)
        rec.pop("output_text", None)
        rec["turn1"].pop("output_text", None)
        return rec

    def run(self, job):
        p = job["payload"]
        return self._conversation(p["turn1"], p["turn2"], p["turn1_max_tokens"], p["max_tokens"], job["seed"])


# ---------------------------------------------------------------------------------------------------
# FLUX.2 Klein
# ---------------------------------------------------------------------------------------------------
class FluxAdapter(Adapter):
    """flux2-klein/app/flux_app.py: get_model() once (as the app's main does: the loader finds the model in
    the MODEL global on the first call), then generate(prompt, size, seed) -> PIL.Image. flux_app.py is
    imported unmodified (pairing.json pins its source)."""

    kind = "image"

    def load(self):
        self.m = _import_app(self.model_spec.app_dir, "flux_app")
        self.m.get_model()

    def tuned_function(self):
        return self.m.generate

    def _generate(self, prompt, size, seed):
        seed_all(seed)
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        image = self.m.generate(prompt, size, seed)
        rgb = image.convert("RGB")
        data = rgb.tobytes()
        t1 = time.perf_counter()
        latency = t1 - t0
        return image, {
            "latency_s": round(latency, 6),
            "images_per_min": round(60.0 / latency, 4),
            "peak_mem_gb": round(mx.get_peak_memory() / 1e9, 4),
            "width": rgb.width, "height": rgb.height,
            "output_sha256": hashlib.sha256(data).hexdigest(),
        }

    def warmup(self):
        _, rec = self._generate("A simple still life of three apples on a wooden table", self.size, 7)
        return rec

    def run(self, job):
        p = job["payload"]
        image, rec = self._generate(p["prompt"], p["size"], p["seed"])
        out = self.settings.get("save_images_dir")
        if out:
            path = Path(out) / self.spec["arm"] / f"{p['prompt_id']}_{p['size']}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            image.save(path)
            rec["image_path"] = str(path)
        return rec


# ---------------------------------------------------------------------------------------------------
# Whisper
# ---------------------------------------------------------------------------------------------------
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".aiff", ".aif", ".ogg", ".opus", ".webm", ".mp4", ".caf", ".aac"}


class WhisperAdapter(Adapter):
    """The user's transcribe_app: Transcriber() (loads the model), then
    transcribe_audio(audio, language=...) on a 16 kHz float32 clip cut by the harness."""

    kind = "asr"

    def load(self):
        root, module, engine_file = find_whisper_engine(self.settings["whisper_app_dir"])
        sys.path.insert(0, str(root))
        self.engine = importlib.import_module(module)
        self.package = module.rpartition(".")[0]
        self.engine_file = engine_file
        self.sr = int(getattr(self.engine, "SAMPLE_RATE", 16000))
        self.load_audio = getattr(self.engine, "load_audio", None) or \
            importlib.import_module(f"{self.package}.audio").load_audio
        self.transcriber = self.engine.Transcriber()
        self._audio_cache = {}
        self._slices = None

    def tuned_function(self):
        return self.engine.Transcriber.__dict__["transcribe_audio"]

    def describe(self):
        return {"engine": str(self.engine_file), "model_path": str(getattr(self.transcriber, "model_path", None))}

    def _audio(self, path: Path):
        key = str(path)
        if key not in self._audio_cache:
            self._audio_cache[key] = np.asarray(self.load_audio(str(path)), dtype=np.float32)
        return self._audio_cache[key]

    def _slice_plan(self, audio_dir: Path, duration: int):
        files = sorted(p for p in audio_dir.rglob("*") if p.suffix.lower() in AUDIO_EXTS and p.is_file())
        if not files:
            raise FileNotFoundError(f"no audio files in {audio_dir}")
        per_file = []
        for f in files:
            n = len(self._audio(f)) // (duration * self.sr)
            per_file.append([(f, k * duration) for k in range(n)])
        windows, depth = [], 0
        while any(depth < len(w) for w in per_file):
            windows += [w[depth] for w in per_file if depth < len(w)]
            depth += 1
        return windows

    def clip(self, payload):
        audio_dir = Path(payload["audio_dir"]).expanduser()
        d, entry = int(payload["duration_s"]), payload.get("entry")
        if entry and (audio_dir / entry["file"]).is_file():
            path, offset, language, mode = audio_dir / entry["file"], float(entry.get("offset_s", 0)), entry.get("language"), "files"
        else:
            if self._slices is None:
                self._slices = {}
            if d not in self._slices:
                self._slices[d] = self._slice_plan(audio_dir, d)
            windows = self._slices[d]
            i = int(payload["clip_index"])
            if i >= len(windows):
                raise ValueError(f"slice mode: {audio_dir} holds only {len(windows)} non-overlapping {d}s windows, "
                                 f"clip {i + 1} needs more audio")
            path, offset = windows[i]
            language, mode = (entry or {}).get("language"), "slice"
        audio = self._audio(path)
        start, n = int(round(offset * self.sr)), d * self.sr
        seg = audio[start:start + n]
        if len(seg) < n:
            raise ValueError(f"{path} holds {len(audio) / self.sr:.1f}s; clip needs {offset + d:.1f}s")
        return np.ascontiguousarray(seg), {"file": str(path), "offset_s": offset, "language": language, "mode": mode}

    def _transcribe(self, audio, language, seed):
        seed_all(seed)
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        tr = self.transcriber.transcribe_audio(audio, language=language)
        t1 = time.perf_counter()
        data = dataclasses.asdict(tr) if dataclasses.is_dataclass(tr) else dict(vars(tr))
        data.pop("elapsed", None)
        canonical = json.dumps(data, sort_keys=True, ensure_ascii=False, default=str)
        dur = len(audio) / self.sr
        latency = t1 - t0
        return {
            "audio_duration_s": round(dur, 3),
            "latency_s": round(latency, 6),
            "realtime_factor": round(dur / latency, 4),
            "peak_mem_gb": round(mx.get_peak_memory() / 1e9, 4),
            "output_sha256": sha256_text(canonical),
            "output_text": data.get("text", ""),
            "language": data.get("language"),
            "segments": len(data.get("segments") or []),
            "app": {"elapsed": getattr(tr, "elapsed", None)},
        }

    def warmup(self):
        first = self.spec["block"]["jobs"][0]["payload"]
        audio, where = self.clip(first)
        rec = self._transcribe(audio[: min(len(audio), 30 * self.sr)], where["language"], WARMUP_SEED)
        rec.pop("output_text", None)
        return rec | {"clip": where}

    def run(self, job):
        audio, where = self.clip(job["payload"])
        return self._transcribe(audio, where["language"], job["seed"]) | {"clip": where}


ADAPTERS = {"qwen3-8b": QwenAdapter, "bonsai-9b": BonsaiAdapter, "gemma-4-26b": GemmaAdapter,
            "lfm3-vl": LfmAdapter, "flux2-klein": FluxAdapter, "whisper": WhisperAdapter}


def make(spec: dict) -> Adapter:
    return ADAPTERS[spec["model"]](spec)
