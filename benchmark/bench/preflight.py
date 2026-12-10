"""Will the Backcountry arm actually run the faster version? Checked without loading any model.

    python -m bench.preflight --model qwen3-8b [--whisper-app-dir DIR] [--whisper-audio-dir DIR]

Prints one JSON object: {"model", "ok", "errors": [...], "warnings": [...], "info": {...}}.
An error means the Backcountry arm would not activate (or the model cannot run at all); the
orchestrator skips the model unless --force. The checks call the installed loader's own decisions
(backcountry_runtime.tune / apply / pairing), so they follow whichever loader version is installed:

  - the app module imports, and the function is marked with @backcountry.tune;
  - the loader looks at the bundle beside the app (older loaders only consider a bundle that has
    swap_table.json, which the FLUX.2 and Whisper bundles do not have);
  - the bundle is made for this function (tuned_for / made_for_function);
  - run.py's "# written as:" digest matches the function as written now;
  - MLX and the libraries pinned in requirements.txt match the venv (_version_problem, changed_libraries);
  - run.py's sha256 matches model_loop.py's RUN_SHA256;
  - pairing.json's code entries match the app's code (newer loaders enforce them);
  - the Hugging Face weights are in the local cache (HF_HUB_OFFLINE=1);
  - per-model inputs: LFM3-VL's images; Whisper's app folder, bundle placement and audio.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import platform
import re
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from .config import (DEFAULT_PYTHON, LFM_IMAGES, LOADER_SOURCE, MODELS, PROMPTS_DIR, WHISPER_BUNDLE,
                     find_whisper_engine, whisper_bundle_dir)

UV_REINSTALL = (f"uv pip install --python {DEFAULT_PYTHON} --reinstall --no-deps "
                f"{LOADER_SOURCE.parents[1]}")


class Report:
    def __init__(self, model):
        self.model, self.errors, self.warnings, self.info = model, [], [], {}

    def error(self, msg):
        self.errors.append(msg)

    def warn(self, msg):
        self.warnings.append(msg)

    def to_json(self):
        return {"model": self.model, "ok": not self.errors, "errors": self.errors,
                "warnings": self.warnings, "info": self.info}


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_runtime(r: Report) -> dict:
    try:
        import backcountry  # noqa: F401
        import backcountry_runtime.tune as tune
        from backcountry_runtime import apply
    except Exception as error:
        r.error(f"backcountry is not importable in this Python: {type(error).__name__}: {error}")
        return {}
    from importlib.metadata import version
    r.info["backcountry_loader"] = version("backcountry-loader")
    r.info["runtime_dir"] = str(Path(tune.__file__).parent)
    install_src = inspect.getsource(tune.install_stored)
    marker = "bundle.json" if '(beside / "bundle.json")' in install_src else "swap_table.json"
    r.info["runtime_looks_for"] = marker
    if "a faster version of itself (the same outputs)" not in inspect.getsource(tune):
        r.warn("the installed loader's banner text differs from 'runs a faster version of itself (the same outputs)'; "
               "activation is still checked in-process, but update bench/activation.py BANNER_RE")
    source_tune = LOADER_SOURCE / "tune.py"
    if source_tune.is_file() and _file_sha(source_tune) != _file_sha(Path(tune.__file__)):
        r.info["runtime_differs_from_source"] = str(LOADER_SOURCE)
    return {"tune": tune, "apply": apply, "marker": marker}


def _pairing_module(rt: dict):
    try:
        return importlib.import_module("backcountry_runtime.pairing"), "installed"
    except ImportError:
        pass
    path = LOADER_SOURCE / "pairing.py"
    if path.is_file():
        spec = importlib.util.spec_from_file_location("bench_pairing_source", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, "source"
    return None, None


def check_bundle(r: Report, rt: dict, fn, bundle: Path, app_file: Path) -> None:
    tune, apply = rt["tune"], rt["apply"]
    r.info["bundle"] = str(bundle)
    if not bundle.is_dir():
        r.error(f"no bundle at {bundle}")
        return
    for name in ("run.py", "model_loop.py", "bundle.json"):
        if not (bundle / name).is_file():
            r.error(f"bundle is missing {name}")
    beside = tune.results_dir(fn.__code__.co_filename, fn.__qualname__)
    if beside.resolve() != bundle.resolve():
        r.error(f"the loader looks for this function's result in {beside}, not {bundle}")
    if not (bundle / rt["marker"]).is_file():
        return
    made_for = tune.tuned_for(bundle)
    try:
        matches = tune.made_for_function(made_for, fn, beside=True)
    except TypeError:
        matches = tune.made_for_function(made_for, fn)
    if not matches:
        r.error(f"the bundle is not made for {fn.__module__}:{fn.__qualname__} (bundle.json/swap_table.json entry)")
    run = (bundle / "run.py").read_text() if (bundle / "run.py").is_file() else ""
    lines = run.split("\n")
    written = lines[1][len(tune.WRITTEN_AS):].strip() if len(lines) > 1 and lines[1].startswith(tune.WRITTEN_AS) else None
    now = tune.digest(tune.written_as(fn))
    if written is not None and written != now:
        r.error(f"{fn.__qualname__} changed since its faster version was made (run.py written as {written[:12]}, "
                f"the app now {now[:12]}): it would run as written")
    loop = (bundle / "model_loop.py").read_text() if (bundle / "model_loop.py").is_file() else ""
    m = re.search(r"RUN_SHA256 = '([0-9a-f]{64})'", loop)
    if m and run and m.group(1) != hashlib.sha256((bundle / "run.py").read_bytes()).hexdigest():
        r.error("run.py's sha256 differs from model_loop.py's RUN_SHA256 (the faster version would not load)")
    pairing_file = bundle / "pairing.json"
    if pairing_file.is_file():
        pairing, where = _pairing_module(rt)
        doc = json.loads(pairing_file.read_text())
        enforced = rt["marker"] == "bundle.json" or where == "installed"
        drift = []
        if pairing is not None:
            home = app_file.resolve().parent
            for entry in doc.get("code") or []:
                path = home / entry["file"]
                text = path.read_text() if path.is_file() else None
                if text is None:
                    now_src = None
                elif "function" in entry:
                    now_src = pairing.function_source(text, entry["function"])
                else:
                    now_src = pairing.names_source(text, [entry["name"]]).get(entry["name"])
                if now_src != entry["source"]:
                    what = entry.get("function") or entry.get("name")
                    drift.append(f"`{what}` in {entry['file']} {'is gone' if now_src is None else 'changed'}")
        values = [f"{'self.' if v.get('self') else v.get('file', '') + ':'}{v['name']} = {v.get('shown')}"
                  for v in doc.get("values") or []]
        r.info["pairing_values"] = values
        if drift:
            (r.error if enforced else r.warn)(
                "pairing.json: " + "; ".join(drift) + (" (the loader would run it as written)" if enforced
                                                       else " (enforced once the newer loader is installed)"))
        if values:
            r.warn("pairing.json records values the newer loader compares on the first call: " + "; ".join(values)
                   + ". If this machine's differ, that loader runs the function as written (the harness then "
                     "reports the Backcountry arm as not active)")


def check_versions(r: Report, rt: dict, bundle: Path) -> None:
    apply = rt["apply"]
    meta = json.loads((bundle / "bundle.json").read_text()) if (bundle / "bundle.json").is_file() else {}
    problem = apply._version_problem(meta.get("mlx"))
    if problem:
        r.error(f"MLX: {problem}")
    changed = apply.changed_libraries(bundle)
    if changed:
        names = {c.split()[0].lower().replace("_", "-") for c in changed}
        pins = [line.strip() for line in (bundle / "requirements.txt").read_text().splitlines()
                if line.strip() and not line.startswith("#")
                and re.split(r"[=<>!~ ]", line.strip())[0].lower().replace("_", "-") in names] \
            if (bundle / "requirements.txt").is_file() else []
        r.error("libraries differ from the bundle's requirements.txt, so the faster version would not be used: "
                + "; ".join(changed) + f". Match them: uv pip install --python {DEFAULT_PYTHON} "
                + " ".join(f"'{p}'" for p in pins))


def check_hf(r: Report, repos) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        r.error(f"huggingface_hub missing: {error}")
        return
    for repo in repos:
        try:
            path = snapshot_download(repo, local_files_only=True)
            r.info.setdefault("hf_cache", {})[repo] = path
        except Exception as error:
            from huggingface_hub.constants import HF_HUB_CACHE
            snapshots = Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}" / "snapshots"
            present = [p for p in snapshots.glob("*") if any(p.iterdir())] if snapshots.is_dir() else []
            if present:
                r.info.setdefault("hf_cache", {})[repo] = str(present[0])
                r.warn(f"{repo}: the cached snapshot is partial ({type(error).__name__}); fine when the app only "
                       f"reads the files it has ({', '.join(sorted(p.name for p in present[0].iterdir()))})")
                continue
            r.error(f"{repo} is not in the local Hugging Face cache (HF_HUB_OFFLINE=1): {type(error).__name__}. "
                    f"Download it once: HF_HUB_OFFLINE=0 {Path(DEFAULT_PYTHON).parent}/hf download {repo}")


def import_marked(r: Report, root: Path, module: str, qualname: str):
    sys.path.insert(0, str(root))
    try:
        mod = importlib.import_module(module)
    except Exception as error:
        r.error(f"importing {module} from {root} failed: {type(error).__name__}: {error}")
        return None, None
    owner = mod
    *parents, name = qualname.split(".")
    for part in parents:
        owner = getattr(owner, part)
    tuned = owner.__dict__[name] if isinstance(owner, type) else getattr(owner, name)
    fn = getattr(tuned, "__backcountry_tune__", None)
    if fn is None:
        r.error(f"{module}.{qualname} is not marked with @backcountry.tune")
    return mod, fn


def check_whisper(r: Report, app_dir: str | None, audio_dir: str | None):
    if not app_dir:
        r.error("Whisper needs the transcribe app, which is not in this folder (engine.py is absent). Pass "
                "--whisper-app-dir DIR, the folder holding transcribe_app/ (engine.py with the @backcountry.tune "
                "Transcriber.transcribe_audio, and audio.py), and --whisper-audio-dir DIR with speech audio "
                f"(layout: {PROMPTS_DIR / 'whisper_manifest.json'}). The bundle in {WHISPER_BUNDLE.parent} goes "
                "beside engine.py: --whisper-install-bundle copies it there")
        return None
    try:
        root, module, engine_file = find_whisper_engine(app_dir)
    except FileNotFoundError as error:
        r.error(str(error))
        return None
    r.info["engine"] = str(engine_file)
    bundle = whisper_bundle_dir(engine_file)
    if not bundle.is_dir():
        r.error(f"the Whisper bundle must sit beside engine.py, at {bundle}: rerun with --whisper-install-bundle, "
                f"or: mkdir -p '{bundle.parent}' && cp -R '{WHISPER_BUNDLE}' '{bundle.parent}/'")
    if not audio_dir:
        r.error("--whisper-audio-dir is required (speech audio to cut into 15/30/60/120 s clips)")
    else:
        d = Path(audio_dir).expanduser()
        exts = {".wav", ".flac", ".mp3", ".m4a", ".aiff", ".aif", ".ogg", ".opus", ".webm", ".mp4", ".caf", ".aac"}
        files = [p for p in d.rglob("*") if p.suffix.lower() in exts] if d.is_dir() else []
        if not files:
            r.error(f"no audio files in {d}")
        manifest = json.loads((PROMPTS_DIR / "whisper_manifest.json").read_text())
        listed = [e for v in manifest["durations"].values() for e in v]
        present = sum((d / e["file"]).is_file() for e in listed)
        r.info["audio_files"] = len(files)
        r.info["manifest_files_present"] = f"{present}/{len(listed)}"
        if files and present < len(listed):
            r.warn(f"{len(listed) - present} manifest clips are absent: those are cut from the folder's audio "
                   "(slice mode: consecutive windows, round-robin across files)")
    return root, module, engine_file, bundle


def run(model: str, whisper_app_dir: str | None, whisper_audio_dir: str | None) -> dict:
    spec = MODELS[model]
    r = Report(model)
    r.info["python"] = platform.python_version()
    try:
        import mlx.core as mx
        r.info["mlx"] = mx.__version__
    except Exception as error:
        r.error(f"mlx not importable: {error}")
    rt = check_runtime(r)
    shipped = spec.bundle_dir or WHISPER_BUNDLE
    if rt and shipped.is_dir() and not (shipped / rt["marker"]).is_file():
        r.error(f"the installed loader ({r.info.get('runtime_dir')}) only takes a bundle with {rt['marker']}, which "
                f"this bundle ({shipped.name}) does not have, so the Backcountry arm would silently run as written. "
                f"Install the newer loader from {LOADER_SOURCE.parents[1]}: {UV_REINSTALL}")
    if rt and shipped.is_dir():
        check_versions(r, rt, shipped)
    check_hf(r, spec.hf_repos)
    if spec.kind == "vlm":
        doc = json.loads((PROMPTS_DIR / spec.prompts_file).read_text())
        images = {i for b in doc["buckets"].values() for p in b for i in (p["turn1"]["image"], p["turn2"]["image"])}
        missing = [i for i in sorted(images) if not (LFM_IMAGES / i).is_file()]
        if missing:
            r.error(f"images missing from {LFM_IMAGES}: {', '.join(missing)}")
    if spec.kind == "asr":
        found = check_whisper(r, whisper_app_dir, whisper_audio_dir)
        if not found:
            return r.to_json()
        root, module, app_file, bundle = found
    else:
        root, module, app_file, bundle = spec.app_dir, spec.app_module, spec.app_dir / f"{spec.app_module}.py", spec.bundle_dir
    if not rt:
        return r.to_json()
    mod, fn = import_marked(r, root, module, spec.qualname)
    if fn is not None:
        check_bundle(r, rt, fn, bundle, app_file)
    if spec.key == "lfm3-vl" and mod is not None:
        settings = getattr(mod, "GENERATION_SETTINGS", None)
        r.info["generation_settings"] = settings
    return r.to_json()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--whisper-app-dir")
    ap.add_argument("--whisper-audio-dir")
    args = ap.parse_args(argv)
    try:
        out = run(args.model, args.whisper_app_dir, args.whisper_audio_dir)
    except Exception as error:
        import traceback
        out = {"model": args.model, "ok": False, "errors": [f"preflight crashed: {type(error).__name__}: {error}"],
               "warnings": [], "info": {"traceback": traceback.format_exc()}}
    print("BENCH_PREFLIGHT " + json.dumps(out, default=str), flush=True)


if __name__ == "__main__":
    main()
