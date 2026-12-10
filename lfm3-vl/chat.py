"""Multi-turn image chat with LFM3-VL-2B running locally through MLX-VLM.

Usage:
    python chat.py
    python chat.py --think                # let the model reason before answering

In the chat:
    /image <path> [question]   attach an image (optionally ask about it right away)
    /reset                     start a new conversation
    /quit                      exit
Anything else is sent as a message about the conversation so far.
"""

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import backcountry  # noqa: E402
from mlx_vlm import PromptCacheState, load, stream_generate  # noqa: E402
from mlx_vlm.prompt_utils import apply_chat_template  # noqa: E402

MODEL = "LiquidAI/LFM3-VL-2B-MLX-4bit"

SYSTEM_PROMPT = (
    "You are a helpful assistant that can see images the user shares. "
    "Describe and reason about what is actually visible, and say so when you "
    "are unsure or something can't be determined from the image. "
    "Give complete, practical answers in a friendly tone: explain what you see "
    "and why it matters, and use short lists or steps when they make advice "
    "easier to follow. Avoid filler and don't repeat the question. "
    "If the user asks about an image that hasn't been shared in this "
    "conversation, say so instead of guessing."
)

# Recommended sampling settings from the model card.
GENERATION_SETTINGS = dict(
    temperature=0.1,
    top_p=1.0,
    top_k=50,
    min_p=0.0,
    repetition_penalty=1.1,
)


@dataclass
class TurnStats:
    prompt_tokens: int = 0
    cached_tokens: int = 0
    generation_tokens: int = 0
    prompt_tps: float = 0.0
    generation_tps: float = 0.0
    finish_reason: str = ""
    time_to_first_token: float = 0.0
    total_time: float = 0.0
    peak_memory_gb: float = 0.0


# Reasoning traces are long; give them room so the answer isn't cut off.
DEFAULT_MAX_TOKENS = 1024
DEFAULT_MAX_TOKENS_THINKING = 2048


class VisionChat:
    def __init__(self, model_path=MODEL, system_prompt=SYSTEM_PROMPT,
                 max_tokens=None, enable_thinking=False):
        self.model, self.processor = load(model_path)
        self.system_prompt = system_prompt
        self.enable_thinking = enable_thinking
        self.max_tokens = max_tokens or (
            DEFAULT_MAX_TOKENS_THINKING if enable_thinking else DEFAULT_MAX_TOKENS
        )
        self.reset()

    def reset(self):
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.images = []  # every image in the conversation, in order
        # Reuses the KV cache for the shared prefix between turns, so text-only
        # follow-ups don't re-process the whole conversation. (Turns that add an
        # image, and thinking mode, where old reasoning is dropped from history,
        # fall back to a full prefill.)
        self.cache_state = PromptCacheState()

    @backcountry.tune
    def send(self, text, image=None):
        """Add a user turn and stream the reply. Yields text chunks.

        After the generator is exhausted, ``self.last_stats`` holds timings.
        """
        if image is not None:
            image = str(Path(image).expanduser())
            if not Path(image).is_file():
                raise FileNotFoundError(image)
            self.images.append(image)
            content = [{"type": "image"}, {"type": "text", "text": text}]
        else:
            content = text
        self.messages.append({"role": "user", "content": content})

        prompt = apply_chat_template(
            self.processor,
            self.model.config,
            self.messages,
            num_images=len(self.images),
            enable_thinking=self.enable_thinking,
        )

        stats = TurnStats()
        reply = ""
        start = time.perf_counter()
        try:
            for chunk in stream_generate(
                self.model,
                self.processor,
                prompt,
                image=self.images or None,
                max_tokens=self.max_tokens,
                prompt_cache_state=self.cache_state,
                enable_thinking=self.enable_thinking,
                **GENERATION_SETTINGS,
            ):
                if chunk.text:
                    if not reply:
                        stats.time_to_first_token = time.perf_counter() - start
                    reply += chunk.text
                    yield chunk.text
                stats.prompt_tokens = chunk.prompt_tokens
                stats.cached_tokens = chunk.cached_tokens
                stats.generation_tokens = chunk.generation_tokens
                stats.prompt_tps = chunk.prompt_tps
                stats.generation_tps = chunk.generation_tps
                stats.peak_memory_gb = chunk.peak_memory
                stats.finish_reason = chunk.finish_reason or stats.finish_reason
        except BaseException:
            # Keep history consistent if generation fails or is interrupted.
            self.messages.pop()
            if image is not None:
                self.images.pop()
            raise

        stats.total_time = time.perf_counter() - start
        self.last_stats = stats
        # With thinking on, the reply is "<reasoning></think><answer>"; the chat
        # template drops the reasoning from earlier turns by itself.
        self.messages.append({"role": "assistant", "content": reply.strip()})


def format_stats(s: TurnStats) -> str:
    cached = f", {s.cached_tokens} cached" if s.cached_tokens else ""
    cut = " | CUT OFF at max tokens" if s.finish_reason == "length" else ""
    return (
        f"[{s.prompt_tokens} prompt tokens{cached} @ {s.prompt_tps:.0f} tok/s | "
        f"{s.generation_tokens} generated @ {s.generation_tps:.1f} tok/s | "
        f"first token {s.time_to_first_token:.2f}s | total {s.total_time:.2f}s | "
        f"peak mem {s.peak_memory_gb:.2f} GB{cut}]"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-tokens", type=int, default=None,
                        help=f"default {DEFAULT_MAX_TOKENS}, or {DEFAULT_MAX_TOKENS_THINKING} with --think")
    parser.add_argument("--think", action="store_true", help="enable reasoning mode")
    parser.add_argument("--stats", action="store_true", help="print timing after each reply")
    args = parser.parse_args()

    print(f"Loading {args.model}...")
    chat = VisionChat(args.model, max_tokens=args.max_tokens, enable_thinking=args.think)
    print("Ready. Commands: /image <path> [question], /reset, /quit\n")

    pending_image = None
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue

        if line in ("/quit", "/exit"):
            break
        if line == "/reset":
            chat.reset()
            pending_image = None
            print("(new conversation)\n")
            continue
        if line.startswith("/image"):
            parts = line.split(maxsplit=2)
            if len(parts) < 2:
                print("usage: /image <path> [question]")
                continue
            path = Path(parts[1]).expanduser()
            if not path.is_file():
                print(f"no such file: {path}")
                continue
            if len(parts) == 2:
                pending_image = path
                print(f"(attached {path.name}; now ask something about it)")
                continue
            pending_image, line = path, parts[2]

        print("assistant> ", end="", flush=True)
        try:
            for text in chat.send(line, image=pending_image):
                print(text, end="", flush=True)
        except KeyboardInterrupt:
            print("\n(interrupted)\n")
            continue
        finally:
            pending_image = None
        print()
        if args.stats:
            print(format_stats(chat.last_stats))
        print()


if __name__ == "__main__":
    main()
