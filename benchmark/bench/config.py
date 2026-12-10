"""Paths, the six benchmarked models, and the defaults every part of the harness shares.

Standard library only: the orchestrator imports this under any Python 3; the worker and preflight
subprocesses import it under the project's venv.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parents[1]
ROOT = BENCH_DIR.parent                       # repo root (backcountry-benchmarks)
PROMPTS_DIR = BENCH_DIR / "prompts"
RESULTS_DIR = BENCH_DIR / "backcountry-results"

# Override with BACKCOUNTRY_PYTHON / BACKCOUNTRY_LOADER_SOURCE when not using local defaults.
DEFAULT_PYTHON = os.environ.get("BACKCOUNTRY_PYTHON") or "/Users/shivamgarg/dev/backcountry/.venv/bin/python"
LOADER_SOURCE = Path(
    os.environ.get(
        "BACKCOUNTRY_LOADER_SOURCE",
        "/Users/shivamgarg/dev/backcountry-loader/src/backcountry_runtime",
    )
)

ARMS = ("control", "backcountry")

DEFAULT_LENGTHS = (256, 512, 1024, 2048)
DEFAULT_FLUX_SIZES = (512, 1024)
DEFAULT_WHISPER_DURATIONS = (15, 30, 60, 120)
DEFAULT_PROMPTS_PER_SIZE = 12
DEFAULT_BLOCK_SIZE = 6
DEFAULT_COOLDOWN_S = 15.0
DEFAULT_WARMUP_TOKENS = 64
DEFAULT_VLM_TURN1_TOKENS = 128


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    kind: str                    # "llm" | "vlm" | "image" | "asr"
    app_dir: Path | None         # None: given on the command line (Whisper)
    app_module: str              # module imported from app_dir (Whisper: resolved at run time)
    qualname: str                # the @backcountry.tune function
    prompts_file: str
    hf_repos: tuple[str, ...] = ()
    # setup() helper flags that must be truthy when the found loop is ready (the bundle's fast path)
    required_flags: tuple[str, ...] = ()
    size_unit: str = "output tokens"
    note: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def bundle_dir(self) -> Path | None:
        if self.app_dir is None:
            return None
        return self.app_dir / "backcountry-results" / self.qualname


MODELS: dict[str, ModelSpec] = {
    "qwen3-8b": ModelSpec(
        key="qwen3-8b", label="Qwen3 8B", kind="llm",
        app_dir=ROOT / "qwen3-8b-12h-drafter", app_module="chat", qualname="ChatSession.send",
        prompts_file="text_prompts.json",
        hf_repos=("mlx-community/Qwen3-8B-4bit", "mlx-community/Qwen3-0.6B-4bit"),
        required_flags=("supported", "draft_path"),
        note="exact speculative decoding with a Qwen3-0.6B-4bit drafter; max_tokens via ChatSession(max_tokens=...)"),
    "bonsai-9b": ModelSpec(
        key="bonsai-9b", label="Bonsai 2 9B", kind="llm",
        app_dir=ROOT / "bonsai-9b", app_module="chat", qualname="ChatSession.send",
        prompts_file="text_prompts.json",
        hf_repos=("prism-ml/Ternary-Bonsai-2-9B-mlx-2bit",),
        required_flags=("fast",),
        note="fused 2-bit decode kernels; max_tokens via chat.SAMPLING[False]['max_tokens'] (read by both arms)"),
    "gemma-4-26b": ModelSpec(
        key="gemma-4-26b", label="Gemma 4 26B", kind="llm",
        app_dir=ROOT / "gemma-4-26b", app_module="chat", qualname="Chat.send",
        prompts_file="text_prompts.json",
        hf_repos=("mlx-community/gemma-4-26B-A4B-it-4bit",),
        required_flags=("fast",),
        note="~15-16 GB: each arm runs alone in its own process"),
    "lfm3-vl": ModelSpec(
        key="lfm3-vl", label="LFM3-VL", kind="vlm",
        app_dir=ROOT / "lfm3-vl", app_module="chat", qualname="VisionChat.send",
        prompts_file="vlm_prompts.json",
        hf_repos=("LiquidAI/LFM3-VL-2B-MLX-4bit",),
        required_flags=("fast", "spec"),
        note="2-turn image follow-up; turn 2 (a new image) is timed"),
    "flux2-klein": ModelSpec(
        key="flux2-klein", label="FLUX.2 Klein", kind="image",
        app_dir=ROOT / "flux2-klein" / "app", app_module="flux_app", qualname="generate",
        prompts_file="flux_prompts.json",
        hf_repos=("black-forest-labs/FLUX.2-klein-4B",),
        size_unit="px (square)",
        note="flux_app.py is pinned by pairing.json: imported and called unmodified"),
    "whisper": ModelSpec(
        key="whisper", label="Whisper", kind="asr",
        app_dir=None, app_module="engine", qualname="Transcriber.transcribe_audio",
        prompts_file="whisper_manifest.json",
        hf_repos=("mlx-community/whisper-large-v3-turbo",),
        size_unit="s of audio",
        note="the user's transcribe_app (engine.py) given with --whisper-app-dir"),
}

ALIASES = {"qwen": "qwen3-8b", "qwen3": "qwen3-8b", "bonsai": "bonsai-9b", "gemma": "gemma-4-26b",
           "lfm": "lfm3-vl", "lfm3": "lfm3-vl", "vlm": "lfm3-vl", "flux": "flux2-klein", "klein": "flux2-klein",
           "asr": "whisper"}

WHISPER_BUNDLE = ROOT / "whisper" / "backcountry-results" / "Transcriber.transcribe_audio"
LFM_IMAGES = ROOT / "lfm3-vl" / "images"


def resolve_models(text: str) -> list[str]:
    if text.strip().lower() in ("all", "*", ""):
        return list(MODELS)
    keys = []
    for part in text.split(","):
        name = ALIASES.get(part.strip().lower(), part.strip().lower())
        if name not in MODELS:
            raise SystemExit(f"unknown model {part!r}; choose from {', '.join(MODELS)} (or 'all')")
        if name not in keys:
            keys.append(name)
    return keys


def find_whisper_engine(app_dir: str | Path) -> tuple[Path, str, Path]:
    """(sys.path root, package-qualified module name, engine.py) for the user's Whisper app.

    Accepts the folder that holds the package (…/app containing transcribe_app/engine.py), the
    package folder itself (…/transcribe_app), or any folder up to two levels above an engine.py
    that defines class Transcriber. engine.py imports `.audio`, so it is always imported as part
    of its package."""
    base = Path(app_dir).expanduser().resolve()
    if not base.is_dir():
        raise FileNotFoundError(f"--whisper-app-dir {base} is not a folder")
    candidates = [base / "engine.py", *sorted(base.glob("*/engine.py")), *sorted(base.glob("*/*/engine.py"))]
    for engine in candidates:
        if engine.is_file() and "class Transcriber" in engine.read_text(errors="replace"):
            package = engine.parent
            if not (package / "__init__.py").is_file() and not (package / "audio.py").is_file():
                continue
            return package.parent, f"{package.name}.engine", engine
    raise FileNotFoundError(
        f"no engine.py defining class Transcriber under {base} (looked in {base}, {base}/*/ and {base}/*/*/). "
        "Point --whisper-app-dir at the folder holding your transcribe_app package "
        "(transcribe_app/engine.py with the @backcountry.tune Transcriber.transcribe_audio, and transcribe_app/audio.py)")


def whisper_bundle_dir(engine_file: Path) -> Path:
    """Where the loader looks for the Whisper result: beside engine.py, as for every marked function."""
    return engine_file.parent / "backcountry-results" / "Transcriber.transcribe_audio"
