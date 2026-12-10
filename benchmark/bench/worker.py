"""One arm of one block, in a fresh process: python -m bench.worker <spec.json>

Loads the app's model, makes one untimed warm-up request, then runs the block's jobs in order,
appending one "measurement" line per job to the model's raw JSONL (flushed and fsynced, so a crash
keeps everything measured before it), and finally one "arm" line with the activation probe.

The orchestrator sets the environment: BACKCOUNTRY_OFF=1 for Control and nothing for Backcountry;
HF_HUB_OFFLINE=1 for both. The worker refuses to run if the environment does not match its arm.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
import traceback
import warnings
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def log(msg: str) -> None:
    print(f"[worker] {msg}", file=sys.stderr, flush=True)


def append(path: Path, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _plain(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    return f"<{type(value).__name__}>"


class ActivationProbe:
    """Counts the calls that reach a found function and keeps the loader's warnings.

    backcountry_runtime.functions.call_found is the single entry point through which a found function
    runs: drop_in's answer calls it (by its module-global name, at call time) only after the model
    signature matched and the per-model setup() succeeded; otherwise it runs the original. So the
    number of call_found calls is the number of requests the faster version actually answered."""

    def __init__(self):
        self.fast_calls = 0
        self.warnings: list[str] = []
        self.installed = False

    def install(self):
        warnings.filterwarnings("always", message=r".*backcountry.*")
        warnings.filterwarnings("always", message=r"the faster ")
        previous = warnings.showwarning

        def showwarning(message, category, filename, lineno, file=None, line=None):
            self.warnings.append(f"{category.__name__}: {message}")
            previous(message, category, filename, lineno, file, line)
        warnings.showwarning = showwarning
        try:
            import backcountry_runtime.functions as functions
        except ImportError as error:
            self.warnings.append(f"probe: backcountry_runtime not importable: {error}")
            return
        original = functions.call_found

        def counting_call_found(*args, **kwargs):
            self.fast_calls += 1
            return original(*args, **kwargs)
        functions.call_found = counting_call_found
        self.installed = True

    def state(self, tuned) -> dict:
        found = getattr(tuned, "__backcountry_found__", None)
        out = {
            "probe_installed": self.installed,
            "backcountry_off_env": bool(os.environ.get("BACKCOUNTRY_OFF")),
            "marked": hasattr(tuned, "__backcountry_tune__"),
            "checked": bool(getattr(tuned, "__backcountry_checked__", False)),
            "found_loop": found is not None,
            "found_from": getattr(getattr(found, "__code__", None), "co_filename", None),
            "fast_calls": self.fast_calls,
            "prepared": None,
            "helper_flags": None,
            "warnings": list(self.warnings),
        }
        code = getattr(found, "__code__", None)
        if code is not None and found.__closure__:
            cells = dict(zip(code.co_freevars, found.__closure__))
            if "prepared" in cells:
                prepared = cells["prepared"].cell_contents
                out["prepared"] = [entry is not None for entry in prepared.values()]
                helpers = next((entry for entry in prepared.values() if entry), None)
                if helpers:
                    out["helper_flags"] = {k: _plain(v) for k, v in helpers.items()}
        return out


def library_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for name in ("mlx", "mlx-metal", "mlx-lm", "mlx-vlm", "mflux", "mlx-whisper", "backcountry-loader",
                 "transformers", "numpy", "pillow", "huggingface_hub"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
    return out


def main(spec_path: str) -> int:
    spec = json.loads(Path(spec_path).read_text())
    arm, model = spec["arm"], spec["model"]
    raw = Path(spec["raw_path"])
    off = bool(os.environ.get("BACKCOUNTRY_OFF"))
    base = {"run_id": spec["run_id"], "model": model, "arm": arm, "block_id": spec["block"]["block_id"],
            "size": spec["block"]["size"]}
    if off != (arm == "control"):
        log(f"environment does not match the {arm} arm (BACKCOUNTRY_OFF={os.environ.get('BACKCOUNTRY_OFF')!r})")
        append(raw, base | {"kind": "arm", "status": "error", "error": "BACKCOUNTRY_OFF does not match the arm"})
        return 2

    probe = ActivationProbe()
    probe.install()
    from . import adapters
    adapter = adapters.make(spec)
    tuned = None
    arm_record = base | {"kind": "arm", "status": "error", "pid": os.getpid(), "python": platform.python_version(),
                         "versions": library_versions(), "jobs": [j["job_id"] for j in spec["block"]["jobs"]],
                         "calls_per_job": adapter.calls_per_job, "warmup_calls": adapter.warmup_calls}
    done = measured_fast = 0
    try:
        t0 = time.perf_counter()
        adapter.load()
        arm_record["load_s"] = round(time.perf_counter() - t0, 3)
        tuned = adapter.tuned_function()
        arm_record["describe"] = adapter.describe()
        log(f"{model} {arm} block {spec['block']['block_id']}: loaded in {arm_record['load_s']}s; warm-up")
        t0 = time.perf_counter()
        warm = adapter.warmup()
        arm_record["warmup"] = {"wall_s": round(time.perf_counter() - t0, 3), **{
            k: v for k, v in warm.items() if k in ("generated_tokens", "finish_reason", "total_s", "latency_s",
                                                  "decode_tps", "output_sha256")}}
        arm_record["after_warmup"] = probe.state(tuned)
        for job in spec["block"]["jobs"]:
            before = probe.fast_calls
            t0 = time.perf_counter()
            metrics = adapter.run(job)
            wall = time.perf_counter() - t0
            fast = probe.fast_calls - before
            measured_fast += fast
            append(raw, base | {"kind": "measurement", "job_id": job["job_id"], "index": job["index"],
                                "seed": job["seed"], "prompt_id": job["payload"].get("prompt_id")
                                or job["payload"].get("clip_id"), "wall_s": round(wall, 4),
                                "fast_calls": fast, "metrics": metrics})
            done += 1
            summary = metrics.get("decode_tps") or metrics.get("images_per_min") or metrics.get("realtime_factor")
            log(f"{job['job_id']} {arm}: {wall:.2f}s  key={summary}  "
                f"finish={metrics.get('finish_reason')}  gen={metrics.get('generated_tokens')}")
        arm_record["status"] = "ok"
    except Exception as error:
        arm_record["error"] = f"{type(error).__name__}: {error}"
        arm_record["traceback"] = traceback.format_exc()
        log(f"{model} {arm} failed after {done} jobs: {arm_record['error']}")
        traceback.print_exc()
    arm_record["measured"] = done
    arm_record["probe"] = probe.state(tuned) if tuned is not None else {
        "backcountry_off_env": off, "fast_calls": probe.fast_calls, "warnings": probe.warnings}
    arm_record["measured_fast_calls"] = measured_fast
    arm_record["expected_fast_calls"] = adapter.calls_per_job * done
    append(raw, arm_record)
    return 0 if arm_record["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
