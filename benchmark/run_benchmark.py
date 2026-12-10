#!/usr/bin/env python3
"""Control (BACKCOUNTRY_OFF=1) vs Backcountry, apples to apples, on this Mac.

For each model, the jobs (one request each) are split into blocks of --block-size jobs of one size.
Each block runs once per arm, each arm in its own fresh process (load, one untimed warm-up, the jobs),
one process at a time, with --cooldown seconds before every process after the first. Blocks alternate
which arm runs first. Every request is seeded identically in both arms; the two outputs are compared
byte for byte. A pair counts only when the Backcountry arm is verified active (the loader's stderr
banner, no fallback warning, every request through the faster function) and Control verified untouched.

  backcountry-results/<model>_raw.jsonl   every measurement, arm and pair record, appended as it happens
  backcountry-results/logs/<model>/       each worker's full stdout+stderr
  backcountry-results/summary.json|md     per-size means, speedups, "Up to X.XXx" headlines

Examples:
  python benchmark/run_benchmark.py --dry-run
  python benchmark/run_benchmark.py --smoke-test --models qwen3-8b
  python benchmark/run_benchmark.py --models qwen3-8b,bonsai-9b,gemma-4-26b --resume
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench import activation, cooling, plan, summarize  # noqa: E402
from bench.config import (ARMS, BENCH_DIR, DEFAULT_BLOCK_SIZE, DEFAULT_COOLDOWN_S, DEFAULT_FLUX_SIZES,  # noqa: E402
                          DEFAULT_LENGTHS, DEFAULT_PROMPTS_PER_SIZE, DEFAULT_PYTHON, DEFAULT_VLM_TURN1_TOKENS,
                          DEFAULT_WARMUP_TOKENS, DEFAULT_WHISPER_DURATIONS, MODELS, RESULTS_DIR, WHISPER_BUNDLE,
                          find_whisper_engine, resolve_models, whisper_bundle_dir)

ECHO = ("backcountry:", "[worker]", "Traceback", "Error", "WARNING", "UserWarning", "RuntimeWarning")


def ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def cooldown_arg(text: str) -> str | float:
    if text.strip().lower() == "auto":
        return "auto"
    val = float(text)
    if val < 0:
        raise argparse.ArgumentTypeError("cooldown must be >= 0 or 'auto'")
    return val


def fmt_cooldown(val: str | float) -> str:
    return "auto (Backcountry Heat: 0s nominal, 2x work after pressure)" if val == "auto" else f"{val:g}s"


def say(msg: str = "") -> None:
    print(msg, flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="all", help=f"comma list of {', '.join(MODELS)}, or all (default)")
    ap.add_argument("--lengths", type=ints, default=list(DEFAULT_LENGTHS),
                    help="LLM/VLM output-token buckets (max_tokens), default 256,512,1024,2048")
    ap.add_argument("--flux-sizes", type=ints, default=list(DEFAULT_FLUX_SIZES), help="FLUX.2 square sizes, default 512,1024")
    ap.add_argument("--whisper-durations", type=ints, default=list(DEFAULT_WHISPER_DURATIONS),
                    help="Whisper clip lengths in seconds, default 15,30,60,120")
    ap.add_argument("--prompts-per-size", type=int, default=DEFAULT_PROMPTS_PER_SIZE, help="default 12")
    ap.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE,
                    help="jobs per arm process; blocks alternate arm order (default 6: two blocks per size)")
    ap.add_argument("--cooldown", type=cooldown_arg, default=None,
                    help=f"seconds idle before every worker process after the first, or 'auto' for Backcountry's Heat policy (default {DEFAULT_COOLDOWN_S:g}; smoke 5)")
    ap.add_argument("--warmup-tokens", type=int, default=DEFAULT_WARMUP_TOKENS, help="untimed warm-up reply budget")
    ap.add_argument("--vlm-turn1-tokens", type=int, default=DEFAULT_VLM_TURN1_TOKENS, help="LFM3-VL turn-1 reply budget")
    ap.add_argument("--resume", action="store_true",
                    help="keep <model>_raw.jsonl and skip blocks already verified (reuses a verified arm of a half-done block)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and preflight; load no model, write nothing")
    ap.add_argument("--smoke-test", action="store_true",
                    help="1 prompt of the first size per model (FLUX 512, Whisper 15 s), block size 1, into backcountry-results/smoke/")
    ap.add_argument("--python", default=DEFAULT_PYTHON, help=f"interpreter for workers (default {DEFAULT_PYTHON})")
    ap.add_argument("--model-python", action="append", default=[], metavar="MODEL=PYTHON",
                    help="a different interpreter for one model (e.g. a venv with the Whisper bundle's pins)")
    ap.add_argument("--results-dir", type=Path, default=None, help=f"default {RESULTS_DIR}")
    ap.add_argument("--whisper-app-dir", help="folder holding transcribe_app/ (engine.py, audio.py)")
    ap.add_argument("--whisper-audio-dir", help="speech audio for the Whisper clips (see prompts/whisper_manifest.json)")
    ap.add_argument("--whisper-install-bundle", action="store_true",
                    help="copy whisper/backcountry-results/Transcriber.transcribe_audio beside engine.py if absent")
    ap.add_argument("--save-images", action="store_true", help="also save FLUX.2 images under backcountry-results/images/")
    ap.add_argument("--force", action="store_true", help="run a model even when its preflight reports errors")
    ap.add_argument("--no-preflight", action="store_true", help="skip the preflight checks")
    ap.add_argument("--summarize-only", action="store_true", help="rebuild summary.json/md from the raw files")
    args = ap.parse_args(argv)
    if args.smoke_test:
        args.lengths, args.flux_sizes, args.whisper_durations = args.lengths[:1], args.flux_sizes[:1], args.whisper_durations[:1]
        args.prompts_per_size, args.block_size = 1, 1
        args.cooldown = 5.0 if args.cooldown is None else args.cooldown
    args.cooldown = DEFAULT_COOLDOWN_S if args.cooldown is None else args.cooldown
    args.results_dir = args.results_dir or (RESULTS_DIR / "smoke" if args.smoke_test else RESULTS_DIR)
    if args.block_size < 1 or args.prompts_per_size < 1:
        ap.error("--block-size and --prompts-per-size must be at least 1")
    return args


def interpreter(args, model: str) -> str:
    for item in args.model_python:
        name, _, path = item.partition("=")
        if resolve_models(name) == [model]:
            return path
    return args.python


# ---------------------------------------------------------------------------------------------------
# subprocesses
# ---------------------------------------------------------------------------------------------------
def worker_env(arm: str) -> dict:
    env = dict(os.environ)
    env.pop("BACKCOUNTRY_OFF", None)
    if arm == "control":
        env["BACKCOUNTRY_OFF"] = "1"
    env.update(HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    env["PYTHONPATH"] = os.pathsep.join([str(BENCH_DIR)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    return env


def run_preflight(args, model: str) -> dict:
    cmd = [interpreter(args, model), "-m", "bench.preflight", "--model", model]
    if args.whisper_app_dir:
        cmd += ["--whisper-app-dir", args.whisper_app_dir]
    if args.whisper_audio_dir:
        cmd += ["--whisper-audio-dir", args.whisper_audio_dir]
    env = worker_env("backcountry")
    try:
        proc = subprocess.run(cmd, cwd=BENCH_DIR, env=env, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"model": model, "ok": False, "errors": [f"preflight did not run: {error}"], "warnings": [], "info": {}}
    for line in proc.stdout.splitlines():
        if line.startswith("BENCH_PREFLIGHT "):
            return json.loads(line[len("BENCH_PREFLIGHT "):])
    return {"model": model, "ok": False, "warnings": [], "info": {},
            "errors": [f"preflight exited {proc.returncode}: {(proc.stderr or proc.stdout)[-1500:]}"]}


def thermal() -> str | None:
    try:
        out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    keep = [line.strip() for line in out.splitlines() if "=" in line or "warning level" in line.lower()]
    return "; ".join(keep) or out.strip()[:200] or None


def run_worker(args, model: str, arm: str, block: plan.Block, settings: dict, raw: Path, workdir: Path,
               logdir: Path, cwd: Path) -> dict:
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{block.block_id}-{arm}-{uuid.uuid4().hex[:6]}"
    spec = {"model": model, "arm": arm, "run_id": run_id, "raw_path": str(raw), "block": block.to_json(),
            "settings": settings}
    spec_path = workdir / f"{run_id}.json"
    spec_path.write_text(json.dumps(spec, indent=1))
    log_path = logdir / f"{block.block_id}_{arm}_{run_id}.log"
    cmd = [interpreter(args, model), "-m", "bench.worker", str(spec_path)]
    therm = thermal()
    say(f"  [{arm:<11}] block {block.block_id}: fresh process ({len(block.jobs)} jobs)  log {log_path.name}")
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        log.write(f"# {' '.join(cmd)}\n# cwd {cwd}\n# BACKCOUNTRY_OFF={'1' if arm == 'control' else '(unset)'}\n")
        proc = subprocess.Popen(cmd, cwd=cwd, env=worker_env(arm), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1, errors="replace")

        def pump():
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if line.lstrip().startswith(ECHO) or any(e in line for e in ("backcountry:", "Error:")):
                    print(f"      {line.rstrip()[:300]}", flush=True)
        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        try:
            code = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            proc.wait()
            raise
        reader.join()
    record = {"kind": "arm_run", "model": model, "arm": arm, "run_id": run_id, "block_id": block.block_id,
              "jobs": [j.job_id for j in block.jobs], "exit_code": code, "wall_s": round(time.time() - t0, 2),
              "log": str(log_path), "thermal_before": therm, "cooldown_s": args.cooldown}
    return record


# ---------------------------------------------------------------------------------------------------
# records
# ---------------------------------------------------------------------------------------------------
def append(path: Path, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


class Ledger:
    """What a model's raw JSONL already holds."""

    def __init__(self, raw: Path):
        self.records = summarize.read_jsonl(raw)

    def arm(self, run_id):
        return next((r for r in reversed(self.records) if r.get("kind") == "arm" and r.get("run_id") == run_id), None)

    def measurements(self, run_id) -> dict:
        return {r["job_id"]: r for r in self.records if r.get("kind") == "measurement" and r.get("run_id") == run_id}

    def block_done(self, block: plan.Block) -> bool:
        valid = {r["job_id"] for r in self.records if r.get("kind") == "pair" and r.get("valid")
                 and r.get("block_id") == block.block_id}
        return all(j.job_id in valid for j in block.jobs)

    def reusable_arm(self, block: plan.Block, arm: str):
        jobs = [j.job_id for j in block.jobs]
        for r in reversed(self.records):
            if (r.get("kind") == "arm_run" and r.get("arm") == arm and r.get("block_id") == block.block_id
                    and r.get("jobs") == jobs and (r.get("verdict") or {}).get("ok")):
                if len(self.measurements(r["run_id"])) == len(jobs):
                    return r
        return None


def judge(model: str, arm: str, run: dict, arm_record: dict | None) -> dict:
    spec = MODELS[model]
    text = Path(run["log"]).read_text(encoding="utf-8", errors="replace") if Path(run["log"]).is_file() else ""
    parsed = activation.parse_log(text)
    v = activation.verdict(arm, spec.qualname, parsed, arm_record, spec.required_flags)
    if run.get("exit_code") not in (0, None) and v["ok"]:
        v = v | {"ok": False, "reasons": v["reasons"] + [f"worker exited {run['exit_code']}"]}
    if arm_record is None:
        tail = "\n".join(text.strip().splitlines()[-6:])
        v = v | {"ok": False, "reasons": v["reasons"] + [f"no arm record written; log tail:\n{tail}"]}
    return v


# ---------------------------------------------------------------------------------------------------
# main loop
# ---------------------------------------------------------------------------------------------------
def settings_for(args) -> dict:
    return {"lengths": args.lengths, "flux_sizes": args.flux_sizes, "whisper_durations": args.whisper_durations,
            "prompts_per_size": args.prompts_per_size, "block_size": args.block_size,
            "warmup_tokens": args.warmup_tokens, "vlm_turn1_tokens": args.vlm_turn1_tokens,
            "whisper_app_dir": str(Path(args.whisper_app_dir).expanduser().resolve()) if args.whisper_app_dir else None,
            "whisper_audio_dir": str(Path(args.whisper_audio_dir).expanduser().resolve()) if args.whisper_audio_dir else None,
            "save_images_dir": str(args.results_dir / "images") if args.save_images else None}


def app_cwd(args, model: str) -> Path | None:
    spec = MODELS[model]
    if spec.app_dir is not None:
        return spec.app_dir
    if not args.whisper_app_dir:
        return None
    try:
        return find_whisper_engine(args.whisper_app_dir)[0]
    except FileNotFoundError:
        return None


def install_whisper_bundle(args) -> None:
    if not (args.whisper_install_bundle and args.whisper_app_dir):
        return
    try:
        _, _, engine = find_whisper_engine(args.whisper_app_dir)
    except FileNotFoundError as error:
        say(f"  whisper: {error}")
        return
    target = whisper_bundle_dir(engine)
    if target.exists():
        say(f"  whisper: bundle already beside engine.py ({target})")
    elif args.dry_run:
        say(f"  whisper: would copy {WHISPER_BUNDLE} -> {target}")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(WHISPER_BUNDLE, target)
        say(f"  whisper: copied the bundle to {target}")


def show_preflight(pf: dict) -> None:
    state = "ready" if pf["ok"] else "NOT READY"
    say(f"  preflight: {state}")
    for e in pf.get("errors", []):
        say(f"    error: {e}")
    for w in pf.get("warnings", []):
        say(f"    warning: {w}")


def block_line(pairs: list[dict], kind: str) -> str:
    metric = summarize.HEADLINE[kind][0]
    ratios = [p["speedup"].get(metric) for p in pairs if p["speedup"].get(metric)]
    exact = sum(p["exact_match"] for p in pairs)
    mean_ratio = sum(ratios) / len(ratios) if ratios else None
    return (f"exact {exact}/{len(pairs)}, {metric} speedup "
            + (f"{mean_ratio:.2f}x (per-request mean)" if mean_ratio else "-"))


def run_model(args, model: str, settings: dict, state: dict) -> None:
    spec = MODELS[model]
    say(f"\n=== {spec.label} ({model}) ===  {spec.note}")
    if model == "whisper":
        install_whisper_bundle(args)
    if not args.no_preflight:
        pf = run_preflight(args, model)
        show_preflight(pf)
        if not pf["ok"] and not args.force:
            say("  skipped: fix the errors above (or --force to run anyway)" if not args.dry_run
                else "  (a real run would skip this model until these are fixed, or --force)")
            if not args.dry_run:
                return
    blocks = plan.build_blocks(model, settings)
    n_jobs = sum(len(b.jobs) for b in blocks)
    say(f"  plan: {n_jobs} jobs in {len(blocks)} blocks -> {2 * len(blocks)} worker processes, "
        f"cooldown {fmt_cooldown(args.cooldown)} before each after the first")
    for line in plan.describe(blocks):
        say(line)
    cwd = app_cwd(args, model)
    if args.dry_run:
        b = blocks[0]
        say(f"  worker: cd {cwd or '<--whisper-app-dir>'} && [BACKCOUNTRY_OFF=1] HF_HUB_OFFLINE=1 "
            f"PYTHONPATH={BENCH_DIR} {interpreter(args, model)} -m bench.worker <spec>.json")
        say(f"  first job: {b.jobs[0].job_id} seed {b.jobs[0].seed} payload keys {sorted(b.jobs[0].payload)}")
        return
    if cwd is None:
        say("  skipped: --whisper-app-dir is required")
        return
    args.results_dir.mkdir(parents=True, exist_ok=True)
    raw = args.results_dir / f"{model}_raw.jsonl"
    if raw.exists() and not args.resume:
        backup = raw.with_name(f"{raw.stem}.{time.strftime('%Y%m%d-%H%M%S')}.bak.jsonl")
        raw.rename(backup)
        say(f"  previous results moved to {backup.name} (use --resume to continue them instead)")
    workdir = args.results_dir / "work" / model
    logdir = args.results_dir / "logs" / model
    workdir.mkdir(parents=True, exist_ok=True)
    logdir.mkdir(parents=True, exist_ok=True)
    failures = 0
    for block in blocks:
        ledger = Ledger(raw)
        if args.resume and ledger.block_done(block):
            say(f"  block {block.block_id}: already verified, skipped")
            continue
        runs, verdicts, arm_records = {}, {}, {}
        for arm in block.order:
            reuse = ledger.reusable_arm(block, arm) if args.resume else None
            if reuse:
                say(f"  [{arm:<11}] block {block.block_id}: reusing verified run {reuse['run_id']}")
                runs[arm], verdicts[arm] = reuse, reuse["verdict"]
                continue
            if state["ran"]:
                if args.cooldown == "auto":
                    state["cooler"].rest_after(state["last_wall_s"])
                else:
                    say(f"  cooldown {args.cooldown:g}s")
                    time.sleep(args.cooldown)
            elif args.cooldown == "auto":
                state["cooler"].calibrate()
            state["ran"] = True
            run = run_worker(args, model, arm, block, settings, raw, workdir, logdir, cwd)
            state["last_wall_s"] = float(run.get("wall_s") or 0.0)
            ledger = Ledger(raw)
            arm_records[arm] = ledger.arm(run["run_id"])
            run["verdict"] = judge(model, arm, run, arm_records[arm])
            append(raw, run)
            runs[arm], verdicts[arm] = run, run["verdict"]
            v = run["verdict"]
            say(f"  [{arm:<11}] {'verified ' + v['state'] if v['ok'] else 'CHECK FAILED'}"
                + ("" if v["ok"] else ": " + " | ".join(v["reasons"])))
        ledger = Ledger(raw)
        measurements = {arm: ledger.measurements(runs[arm]["run_id"]) for arm in ARMS}
        pairs = summarize.pair_records(model, block.to_json(), measurements, verdicts,
                                       {arm: runs[arm]["run_id"] for arm in ARMS})
        for p in pairs:
            append(raw, p)
        ok = verdicts["control"]["ok"] and verdicts["backcountry"]["ok"]
        say(f"  block {block.block_id}: {'counted' if ok else 'NOT counted'}; {block_line(pairs, spec.kind)}")
        if not ok:
            failures += 1
            nothing = not measurements["control"] and not measurements["backcountry"]
            if nothing or failures >= 2:
                say(f"  stopping {model}: {'no request completed' if nothing else 'two blocks failed verification'}; "
                    f"see {logdir}")
                return


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.summarize_only:
        s = summarize.summarize(args.results_dir)
        say((args.results_dir / "summary.md").read_text())
        return 0 if s["models"] else 1
    models = resolve_models(args.models)
    if not Path(args.python).exists():
        say(f"warning: {args.python} does not exist; workers use {sys.executable}")
        args.python = sys.executable
    settings = settings_for(args)
    mode = "DRY RUN (nothing loaded, nothing written)" if args.dry_run else ("SMOKE TEST" if args.smoke_test else "FULL RUN")
    say(f"{mode}: models {', '.join(models)}; lengths {args.lengths}; FLUX {args.flux_sizes}; Whisper "
        f"{args.whisper_durations}s; {args.prompts_per_size} per size; block size {args.block_size}; "
        f"cooldown {fmt_cooldown(args.cooldown)}; results {args.results_dir}")
    state = {"ran": False, "last_wall_s": 0.0,
             "cooler": cooling.AutoCooler(say) if args.cooldown == "auto" and not args.dry_run else None}
    try:
        for model in models:
            run_model(args, model, settings, state)
    except KeyboardInterrupt:
        say("\ninterrupted: everything measured so far is in the raw files; rerun with --resume")
    if args.dry_run:
        return 0
    if any((args.results_dir / f"{m}_raw.jsonl").is_file() for m in MODELS):
        s = summarize.summarize(args.results_dir)
        say("\n" + "\n".join(s["headlines"]) if s["headlines"] else "\nno verified pairs yet")
        say(f"summary: {args.results_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
