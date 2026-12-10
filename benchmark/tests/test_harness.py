"""python -m unittest discover -s benchmark/tests  (standard library only; loads no model)"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench import activation, plan, summarize  # noqa: E402
from bench.config import MODELS  # noqa: E402

ART = "/Users/me/dev/free-agent-results/qwen3-8b-12h-drafter/backcountry-results/ChatSession.send"
# exactly as backcountry_runtime.tune.install_stored prints them
BANNER_FOUND = (f"backcountry: ChatSession.send runs a faster version of itself (the same outputs) from {ART}. "
                "To run it untouched: BACKCOUNTRY_OFF=1, or @backcountry.tune(apply=False); to remove it, delete that folder")
BANNER_LAYERS = (f"backcountry: Chat.send runs a faster version of itself (the same outputs) with 30 optimized layers "
                 f"from {ART}; 2 that replace a whole part are left out. To run it untouched: BACKCOUNTRY_OFF=1")
BANNER_OLD = f"backcountry: generate runs with 12 optimized layers from {ART}. To run it untouched: BACKCOUNTRY_OFF=1"
DECLINED = ("/x/tune.py:384: UserWarning: backcountry: the faster VisionChat.send in VisionChat.send is not used "
            "(checked with other library versions (mlx-vlm 0.8.3 -> 0.8.1)); VisionChat.send runs as written")


def good_arm(arm, n=2, per=1):
    off = arm == "control"
    probe = {"backcountry_off_env": off, "checked": True, "found_loop": not off, "fast_calls": 0 if off else 1 + n * per,
             "prepared": None if off else [True], "helper_flags": None if off else {"supported": True, "draft_path": "/d"},
             "warnings": []}
    return {"status": "ok", "probe": probe, "after_warmup": {"fast_calls": 0 if off else 1},
            "measured_fast_calls": 0 if off else n * per, "expected_fast_calls": n * per}


class Activation(unittest.TestCase):
    def test_banners(self):
        parsed = activation.parse_log("\n".join(["loading", BANNER_FOUND, BANNER_LAYERS, BANNER_OLD]))
        self.assertEqual([b["fn"] for b in parsed["banners"]], ["ChatSession.send", "Chat.send", "generate"])
        self.assertEqual(parsed["banners"][0]["artifact"], ART)
        self.assertEqual(parsed["banners"][1]["layers1"], "30")
        self.assertEqual(parsed["declined"], [])

    def test_declined(self):
        parsed = activation.parse_log(DECLINED + "\nthe faster Chat.send could not set up (OSError: x); the original runs")
        self.assertEqual(len(parsed["declined"]), 2)
        self.assertEqual(parsed["banners"], [])

    def test_backcountry_ok(self):
        v = activation.verdict("backcountry", "ChatSession.send", activation.parse_log(BANNER_FOUND),
                               good_arm("backcountry"), ("supported", "draft_path"))
        self.assertTrue(v["ok"], v["reasons"])

    def test_backcountry_fails_without_banner_or_calls(self):
        rec = good_arm("backcountry")
        rec["measured_fast_calls"] = 1
        v = activation.verdict("backcountry", "ChatSession.send", activation.parse_log("nothing"), rec)
        self.assertFalse(v["ok"])
        self.assertTrue(any("banner" in r for r in v["reasons"]))
        self.assertTrue(any("1 of 2" in r for r in v["reasons"]))

    def test_gate_flag(self):
        rec = good_arm("backcountry")
        rec["probe"]["helper_flags"] = {"supported": True, "draft_path": None}
        v = activation.verdict("backcountry", "ChatSession.send", activation.parse_log(BANNER_FOUND), rec,
                               ("supported", "draft_path"))
        self.assertFalse(v["ok"])

    def test_control(self):
        self.assertTrue(activation.verdict("control", "ChatSession.send", activation.parse_log(""), good_arm("control"))["ok"])
        leaked = activation.verdict("control", "ChatSession.send", activation.parse_log(BANNER_FOUND), good_arm("control"))
        self.assertFalse(leaked["ok"])


class PlanAndSummary(unittest.TestCase):
    settings = {"lengths": [256, 512, 1024, 2048], "flux_sizes": [512, 1024], "whisper_durations": [15, 30, 60, 120],
                "prompts_per_size": 12, "block_size": 6, "warmup_tokens": 64, "vlm_turn1_tokens": 128,
                "whisper_audio_dir": "/tmp/audio"}

    def test_counts_and_order(self):
        for model, n in [("qwen3-8b", 48), ("lfm3-vl", 48), ("flux2-klein", 24), ("whisper", 48)]:
            blocks = plan.build_blocks(model, self.settings)
            self.assertEqual(sum(len(b.jobs) for b in blocks), n)
            self.assertEqual([b.order[0] for b in blocks[:2]], ["control", "backcountry"])
            self.assertEqual(len({j.job_id for b in blocks for j in b.jobs}), n)

    def test_summary(self):
        block = plan.build_blocks("qwen3-8b", self.settings | {"lengths": [256], "prompts_per_size": 2})[0]
        meas = {"control": {}, "backcountry": {}}
        for j in block.jobs:
            meas["control"][j.job_id] = {"metrics": {"decode_tps": 20.0, "prefill_tps": 300.0, "ttft_s": 0.2,
                                                     "total_s": 13.0, "peak_mem_gb": 5.0, "generated_tokens": 256,
                                                     "finish_reason": "length", "output_sha256": "a"}}
            meas["backcountry"][j.job_id] = {"metrics": {"decode_tps": 50.0, "prefill_tps": 300.0, "ttft_s": 0.2,
                                                         "total_s": 5.4, "peak_mem_gb": 5.5, "generated_tokens": 256,
                                                         "finish_reason": "length", "output_sha256": "a"}}
        ok = {"ok": True}
        pairs = summarize.pair_records("qwen3-8b", block.to_json(), meas, {"control": ok, "backcountry": ok},
                                       {"control": "c", "backcountry": "b"})
        with tempfile.TemporaryDirectory() as d:
            raw = Path(d) / "qwen3-8b_raw.jsonl"
            raw.write_text("".join(json.dumps(p) + "\n" for p in pairs) + "{truncated\n")
            s = summarize.summarize(Path(d))
            self.assertEqual(s["headlines"], ["Up to 2.50x decode speed (Qwen3 8B, 256 output tokens)"])
            row = s["models"][0]["rows"][0]
            self.assertEqual((row["n"], row["exact"]), (2, 2))
            self.assertIn("**2.50x**", (Path(d) / "summary.md").read_text())

    def test_registry(self):
        self.assertEqual(set(MODELS), {"qwen3-8b", "bonsai-9b", "gemma-4-26b", "lfm3-vl", "flux2-klein", "whisper"})


if __name__ == "__main__":
    unittest.main()
