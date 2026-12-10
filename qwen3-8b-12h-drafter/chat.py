"""Multi-turn terminal chat with Qwen3-8B (4-bit) running locally via MLX-LM.

    python chat.py                  # thinking mode (Qwen3 default)
    python chat.py --no-think       # plain answers, faster

In-chat commands: /reset clears the conversation, /quit exits.
Qwen3's own soft switches also work: end a message with /think or /no_think.
"""

import argparse
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import backcountry
import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
from mlx_lm.sample_utils import make_sampler

MODEL = "mlx-community/Qwen3-8B-4bit"

SYSTEM_PROMPT = (
    "You are a helpful, knowledgeable assistant. Give accurate, well-organized "
    "answers. Be concise for simple questions and thorough when the user needs "
    "depth. Use Markdown and code blocks where they help. If you are unsure, say so."
)

# Sampling settings recommended by the Qwen3 model card.
# Greedy decoding is explicitly discouraged (it causes repetition loops).
SAMPLING = {
    True: dict(temp=0.6, top_p=0.95, top_k=20, min_p=0.0),   # thinking
    False: dict(temp=0.7, top_p=0.8, top_k=20, min_p=0.0),   # non-thinking
}

DIM, RESET = "\033[2m", "\033[0m"


class ChatSession:
    """Holds the model, the message history, and a KV cache reused across turns."""

    def __init__(self, model_path=MODEL, system_prompt=SYSTEM_PROMPT,
                 thinking=False, max_tokens=2048, context_limit=32768):
        self.model, self.tokenizer = load(model_path)
        self.system_prompt = system_prompt
        self.thinking = thinking
        self.max_tokens = max_tokens
        self.context_limit = context_limit
        self.reset()

    def reset(self):
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.cache = make_prompt_cache(self.model)
        self.cache_tokens = []  # tokens currently held in self.cache

    def _prompt_tokens(self):
        return self.tokenizer.apply_chat_template(
            self.messages, add_generation_prompt=True, enable_thinking=self.thinking
        )

    def _fit_context(self):
        """Drop the oldest exchanges if the prompt plus reply budget would overflow."""
        tokens = self._prompt_tokens()
        while len(tokens) + self.max_tokens > self.context_limit and len(self.messages) > 2:
            del self.messages[1:3]  # oldest user/assistant pair
            tokens = self._prompt_tokens()
        return tokens

    def _reuse_cache(self, tokens):
        """Keep the cached prefix shared with the new prompt; return tokens still to process.

        The chat template drops earlier turns' <think> blocks, so the cache usually
        diverges right after the previous "<|im_start|>assistant"; everything before
        that (system prompt and earlier turns) is reused instead of re-prefilled.
        """
        n = 0
        for a, b in zip(self.cache_tokens, tokens):
            if a != b:
                break
            n += 1
        n = min(n, len(tokens) - 1)  # always feed at least one token
        trim_prompt_cache(self.cache, len(self.cache_tokens) - n)
        self.cache_tokens = tokens[:n]
        return tokens[n:]

    @backcountry.tune
    def send(self, user_text, on_text=None):
        """Add a user message, stream the reply, and return (reply, stats).

        on_text(chunk, is_thinking) is called for every streamed text piece.
        """
        self.messages.append({"role": "user", "content": user_text})
        tokens = self._fit_context()
        new_tokens = self._reuse_cache(tokens)

        # Mirror the template's soft switches so sampling matches the actual mode.
        thinking = self.thinking
        if user_text.rstrip().endswith("/no_think"):
            thinking = False
        elif user_text.rstrip().endswith("/think"):
            thinking = True
        sampler = make_sampler(**SAMPLING[thinking])

        text, generated, in_think = "", [], False
        start = time.perf_counter()
        first_token_at = None
        last = None
        for resp in stream_generate(
            self.model, self.tokenizer, new_tokens,
            max_tokens=self.max_tokens, sampler=sampler, prompt_cache=self.cache,
        ):
            if first_token_at is None:
                first_token_at = time.perf_counter()
            generated.append(resp.token)
            last = resp
            chunk = resp.text
            text += chunk
            if on_text and chunk:
                # Route text to thinking/answer around the <think> tags.
                while chunk:
                    tag = "</think>" if in_think else "<think>"
                    before, found, chunk = chunk.partition(tag)
                    if before:
                        on_text(before, in_think)
                    if found:
                        in_think = not in_think
        elapsed = time.perf_counter() - start

        # Track exactly what the cache now holds (the final token is never fed back).
        self.cache_tokens += new_tokens + generated
        self.cache_tokens = self.cache_tokens[: self.cache[0].offset]

        reply = text.split("</think>")[-1].strip()
        self.messages.append({"role": "assistant", "content": reply})

        stats = {
            "prompt_tokens": len(tokens),
            "prefilled_tokens": len(new_tokens),
            "generated_tokens": last.generation_tokens if last else 0,
            "ttft_s": (first_token_at - start) if first_token_at else elapsed,
            "gen_tps": last.generation_tps if last else 0.0,
            "total_s": elapsed,
            "finish_reason": last.finish_reason if last else None,
            "peak_mem_gb": last.peak_memory if last else 0.0,
        }
        return reply, stats


class StreamPrinter:
    """Writes streamed text to stdout, showing the thinking section dimmed."""

    def __init__(self):
        self.thinking = False

    def __call__(self, chunk, is_thinking):
        if is_thinking != self.thinking:
            sys.stdout.write(DIM if is_thinking else RESET + "\n")
            self.thinking = is_thinking
            chunk = chunk.lstrip("\n")
        sys.stdout.write(chunk)
        sys.stdout.flush()


def format_stats(s):
    line = (f"[{s['generated_tokens']} tokens, {s['gen_tps']:.1f} tok/s, "
            f"TTFT {s['ttft_s']:.2f}s, prefill {s['prefilled_tokens']}/{s['prompt_tokens']} tokens, "
            f"{s['total_s']:.1f}s]")
    if s["finish_reason"] == "length":
        line += " (hit max tokens)"
    return line


def parse_args(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--no-think", action="store_true", help="disable Qwen3 thinking mode")
    p.add_argument("--max-tokens", type=int, default=2048, help="max tokens per reply")
    p.add_argument("--system", default=SYSTEM_PROMPT, help="system prompt")
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args("Chat with Qwen3-8B locally.")
    if args.seed is not None:
        mx.random.seed(args.seed)
    print(f"Loading {args.model} ...")
    chat = ChatSession(args.model, args.system, thinking=False,
                       max_tokens=args.max_tokens)
    print("Ready. /reset to start over, /quit to exit.\n")

    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/quit", "/exit"):
            break
        if user == "/reset":
            chat.reset()
            print("(conversation cleared)\n")
            continue
        print("\nAssistant: ", end="", flush=True)
        try:
            _, stats = chat.send(user, on_text=StreamPrinter())
        except KeyboardInterrupt:
            # Generation was cut off; drop the unanswered turn and start the cache fresh.
            chat.messages.pop()
            chat.cache = make_prompt_cache(chat.model)
            chat.cache_tokens = []
            print("\n(interrupted)\n")
            continue
        print(f"\n\n{DIM}{format_stats(stats)}{RESET}\n")


if __name__ == "__main__":
    main()
