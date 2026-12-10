"""Did Backcountry actually run (and stay off in Control)?

Two independent sources of evidence, both required for a Backcountry arm to count:

1. The loader's own stderr. On a marked function's first call, backcountry_runtime.tune.install_stored
   prints exactly one banner when it installs a result:

       backcountry: ChatSession.send runs a faster version of itself (the same outputs) from <folder>. To run it untouched: ...
       backcountry: ChatSession.send runs with 12 optimized layers from <folder>. ...

   and when it declines, it says why through warnings.warn ("... runs as written", "was not installed into",
   "has changed since its faster version", "is not used (", "did not load (", and the drop-in's
   "could not set up ("). The worker's stderr is captured to a log file and parsed here.

2. The worker's in-process probe (worker.ActivationProbe): the marked function's __backcountry_found__
   (the faster function the loader handed back, None when it ran as written), the number of calls that
   went through backcountry_runtime.functions.call_found (the only way a found function is invoked: a
   model the result was not made for, or a failed setup, silently runs the original instead), whether the
   drop-in's per-model setup succeeded, and the setup() helper flags that gate each bundle's fast path
   (Qwen3's drafter, LFM3-VL's fast/spec probes, ...).

Standard library only.
"""
from __future__ import annotations

import re

BANNER_RE = re.compile(
    r"backcountry: (?P<fn>[\w.<>]+) runs (?P<what>a faster version of itself(?: \(the same outputs\))?"
    r"(?: with (?P<layers1>\d+) optimized layers?)?|with (?P<layers2>\d+|N) optimized layers?) from (?P<artifact>\S+?)"
    r"(?=[;.,]?(?:\s|$))")
SERVER_LOOP_RE = re.compile(r"backcountry: the loop that runs the model for (?P<fn>[\w.]+)'s requests runs a faster")
DECLINED_RE = re.compile(
    r"(?:backcountry: .*?(?:runs as written|was not installed into|has changed since its faster version|"
    r"is not used \(|did not load \(|is not running|was not armed))|(?:the faster [\w.]+ could not set up \()")


def parse_log(text: str) -> dict:
    banners = [m.groupdict() | {"line": m.group(0)} for m in BANNER_RE.finditer(text)]
    declined = sorted({line.strip() for line in text.splitlines() if DECLINED_RE.search(line)})
    return {
        "banners": banners,
        "server_loop": bool(SERVER_LOOP_RE.search(text)),
        "declined": declined,
    }


def verdict(arm: str, qualname: str, log: dict, arm_record: dict | None,
            required_flags: tuple[str, ...] = ()) -> dict:
    """{"ok": bool, "state": "active" | "off" | ..., "reasons": [...]} for one arm, from its parsed
    stderr log and the worker's "arm" record (its probe, and the fast-path calls counted per job)."""
    reasons = []
    banners = [b for b in log.get("banners", []) if b["fn"] == qualname]
    arm_record = arm_record or {}
    probe = arm_record.get("probe") or {}
    declined = list(log.get("declined", [])) + [w for w in probe.get("warnings", []) if DECLINED_RE.search(w)]
    if arm_record.get("status") != "ok":
        reasons.append(f"worker status {arm_record.get('status')!r}: {arm_record.get('error')}")
    if arm == "control":
        if not probe.get("backcountry_off_env"):
            reasons.append("BACKCOUNTRY_OFF was not set in the worker")
        if banners:
            reasons.append(f"loader banner printed in Control: {banners[0]['line']}")
        if probe.get("found_loop"):
            reasons.append("the marked function holds a faster version in Control")
        if probe.get("fast_calls", 0):
            reasons.append(f"{probe['fast_calls']} calls ran through the found function in Control")
        return {"ok": not reasons, "state": "off" if not reasons else "leaked", "reasons": reasons,
                "banner": None, "fast_calls": probe.get("fast_calls", 0)}

    if probe.get("backcountry_off_env"):
        reasons.append("BACKCOUNTRY_OFF was set in the Backcountry worker")
    if not banners:
        reasons.append(f"no loader banner for {qualname} on stderr")
    if declined:
        reasons.append("loader declined: " + " | ".join(declined[:3]))
    if not probe.get("checked"):
        reasons.append("the marked function was never called through its @backcountry.tune wrapper")
    if not probe.get("found_loop"):
        reasons.append("no faster version installed (__backcountry_found__ is None)")
    if not (arm_record.get("after_warmup") or {}).get("fast_calls"):
        reasons.append("the warm-up did not run through the found function")
    calls, expected = arm_record.get("measured_fast_calls", 0), arm_record.get("expected_fast_calls", -1)
    if calls != expected:
        reasons.append(f"{calls} of {expected} measured calls ran through the found function")
    ready = probe.get("prepared")
    if ready is not None and not all(ready):
        reasons.append("the found function's setup did not accept this model (model signature or setup failed)")
    flags = probe.get("helper_flags") or {}
    for name in required_flags:
        if not flags.get(name):
            reasons.append(f"fast path gate {name!r} is {flags.get(name)!r} in the bundle's setup()")
    return {"ok": not reasons, "state": "active" if not reasons else "not active", "reasons": reasons,
            "banner": banners[0]["line"] if banners else None, "fast_calls": calls}
