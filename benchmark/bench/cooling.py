"""Adaptive thermal cooldown mirroring backcountry.harness.measure.heat.

Policy (from backcountry's Heat measurements on a fanless MacBook Air M4):
  1. Calibrate cool GPU speed (20 chained fp16 2048x2048 matmuls) when pressure == 0.
  2. While macOS NSProcessInfo.thermalState == 0 (nominal), rest 0s between worker runs.
  3. On the first pressure trip (thermalState > 0):
       - Wait until thermalState == 0 AND the GPU speed probe returns to its cool range.
       - For every subsequent worker run, rest 2x the previous worker's wall time
         (keeping a ~33% duty cycle so the fanless chassis does not re-trip into erratic
         throttling), and verify thermalState == 0 before resuming.
"""
from __future__ import annotations

import time
from typing import Callable

DUTY_IDLE_FACTOR = 2.0
POLL_INTERVAL_S = 10.0
MAX_COOLDOWN_S = 1800.0


def _load_heat():
    try:
        from backcountry.harness.measure.heat import Heat  # type: ignore
        return Heat.for_machine()
    except Exception:
        return None


class AutoCooler:
    """Tracks macOS thermal pressure and GPU speed probe between worker processes."""

    def __init__(self, say: Callable[[str], None], duty_factor: float = DUTY_IDLE_FACTOR):
        self._say = say
        self._duty_factor = duty_factor
        self._heat = _load_heat()
        self._calibrated = False
        self._recovered_once = False

    def calibrate(self) -> None:
        if self._calibrated:
            return
        self._calibrated = True
        if self._heat is None:
            self._say("  thermal: backcountry.harness.measure.heat unavailable; using 2x work-time rest")
            return
        reading = self._heat.read()
        full = self._heat.calibrate()
        if full is not None and reading is not None:
            self._say(f"  thermal: calibrated cool GPU probe [{full[0]:.1f}, {full[1]:.1f}] ms "
                      f"(die {reading['die_c']:.1f}°C, pressure {reading['pressure']})")
        elif reading is not None:
            self._say(f"  thermal: macOS already under pressure ({reading['pressure']}, die {reading['die_c']:.1f}°C); "
                      f"will calibrate once cool")

    def rest_after(self, work_s: float) -> float:
        """Rest after a worker ran for `work_s` seconds. Returns actual seconds slept."""
        t0 = time.monotonic()
        if self._heat is None:
            wait = min(MAX_COOLDOWN_S, self._duty_factor * max(0.0, work_s))
            if wait > 0:
                self._say(f"  cooldown auto: {wait:.1f}s (2x work)")
                time.sleep(wait)
            return time.monotonic() - t0

        tripped_now = self._heat.check(force=True)
        if self._heat.tripped is None:
            reading = self._heat.read()
            if reading is not None:
                self._say(f"  cooldown auto: 0s (nominal, die {reading['die_c']:.1f}°C)")
            return 0.0

        # First trip: wait for pressure == 0 AND GPU probe back in cool range.
        if tripped_now is not None or not self._recovered_once:
            reason = self._heat.tripped.get("reason", "thermal pressure")
            die = self._heat.tripped.get("die_c")
            die_s = f", die {die:.1f}°C" if die is not None else ""
            self._say(f"  cooldown auto: tripped ({reason}{die_s}); waiting for pressure=0 & cool GPU probe...")
            while time.monotonic() - t0 < MAX_COOLDOWN_S:
                time.sleep(POLL_INTERVAL_S)
                rec = self._heat.recovered()
                if rec is not None:
                    slept = time.monotonic() - t0
                    self._heat.cooled(slept)
                    self._recovered_once = True
                    self._say(f"  cooldown auto: recovered in {slept:.0f}s "
                              f"(probe {rec['probe_ms']:.1f} ms, die {rec['die_c']:.1f}°C); "
                              f"switching to {self._duty_factor:g}x work rest")
                    return slept
            slept = time.monotonic() - t0
            self._recovered_once = True
            self._say(f"  cooldown auto: hit max cooldown ({slept:.0f}s); continuing with {self._duty_factor:g}x rest")
            return slept

        # Subsequent runs after trip: rest 2x work_s, then ensure pressure == 0.
        target = min(MAX_COOLDOWN_S, self._duty_factor * max(0.0, work_s))
        self._say(f"  cooldown auto: {target:.0f}s ({self._duty_factor:g}x {work_s:.0f}s work)")
        if target > 0:
            time.sleep(target)
        while time.monotonic() - t0 < MAX_COOLDOWN_S:
            reading = self._heat.read()
            if reading is None or reading["pressure"] == 0:
                break
            self._say(f"  cooldown auto: pressure still {reading['pressure']} (die {reading['die_c']:.1f}°C); +{POLL_INTERVAL_S:.0f}s")
            time.sleep(POLL_INTERVAL_S)
        return time.monotonic() - t0
