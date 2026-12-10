"""Multi-turn chat with Gemma 4 26B-A4B (4-bit) running locally via MLX-LM.

    python chat.py                 # interactive
    python chat.py --think         # let the model reason before answering

Commands inside the chat: /reset clears the conversation, /quit exits.
"""

import argparse
import copy
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import backcountry
import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler

MODEL = "mlx-community/gemma-4-26B-A4B-it-4bit"

SYSTEM_PROMPT = (
    "You are a knowledgeable, practical assistant. Answer clearly and "
    "accurately. Match the length of your answer to the question: be brief "
    "for simple questions and thorough when detail is needed. Use Markdown "
    "and code blocks where they help. If you are unsure, say so."
)

# Gemma 4 marks its reasoning as <|channel>thought ... <channel|>.
THOUGHT_START, THOUGHT_END = "<|channel>", "<channel|>"
DIM, RESET = "\033[2m", "\033[0m"


class Chat:
    """A conversation whose history is rendered with the model's chat template.

    The KV cache for everything up to the end of the latest user turn is kept
    between turns, so each turn only prefills the previous reply (in its
    canonical, thinking-stripped form) plus the new user message.
    """

    def __init__(self, model, tokenizer, system_prompt=SYSTEM_PROMPT, *,
                 max_tokens=2048, temp=1.0, top_p=0.95, top_k=64,
                 thinking=False):
        self.model = model
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.thinking = thinking
        # Google's recommended sampling settings for Gemma 4.
        self.sampler = make_sampler(temp=temp, top_p=top_p, top_k=top_k)
        self.reset()

    def reset(self):
        self.messages = []
        if self.system_prompt:
            self.messages.append({"role": "system", "content": self.system_prompt})
        self._cache = None
        self._cached_text = ""

    def _render(self, add_generation_prompt):
        # enable_thinking must be passed explicitly: mlx-lm turns it on by
        # default for tokenizers that support thinking.
        return self.tokenizer.apply_chat_template(
            self.messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=self.thinking,
        )

    def _encode(self, text):
        # The template already emits <bos>, so don't add special tokens again.
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _prefill(self, tokens, step=2048):
        for i in range(0, len(tokens), step):
            self.model(mx.array(tokens[i:i + step])[None], cache=self._cache)
            mx.eval([c.state for c in self._cache])

    @backcountry.tune
    def send(self, user_text):
        """Add a user message and stream the reply as text chunks.

        Yields str chunks; when done, `self.last_stats` holds timing info.
        """
        start = time.perf_counter()
        self.messages.append({"role": "user", "content": user_text})
        history = self._render(add_generation_prompt=False)
        prompt = self._render(add_generation_prompt=True)

        if self._cache is None or not history.startswith(self._cached_text):
            self._cache = make_prompt_cache(self.model)
            self._cached_text = ""
        new_tokens = self._encode(history[len(self._cached_text):])
        self._prefill(new_tokens)
        self._cached_text = history

        # Generate on a copy so the stored cache stays at the end of the user
        # turn; the reply is re-added next turn as the template renders it.
        gen_cache = copy.deepcopy(self._cache)
        gen_prompt = self._encode(prompt[len(history):])

        text, first_token_at, last = "", None, None
        for resp in stream_generate(
            self.model, self.tokenizer, gen_prompt,
            max_tokens=self.max_tokens, sampler=self.sampler,
            prompt_cache=gen_cache,
        ):
            if first_token_at is None:
                first_token_at = time.perf_counter()
            text += resp.text
            last = resp
            yield resp.text

        self.messages.append({"role": "assistant", "content": text})
        end = time.perf_counter()
        self.last_stats = {
            "prefill_tokens": len(new_tokens) + len(gen_prompt),
            "context_tokens": len(self._encode(prompt)) + last.generation_tokens,
            "ttft": first_token_at - start,
            "gen_tokens": last.generation_tokens,
            "gen_tps": last.generation_tps,
            "total": end - start,
            "finish_reason": last.finish_reason,
            "peak_mem_gb": last.peak_memory,
        }


def print_stream(chunks, out=sys.stdout):
    """Print streamed chunks, dimming any thought-channel text."""
    in_thought = False
    for chunk in chunks:
        while chunk:
            marker = THOUGHT_END if in_thought else THOUGHT_START
            before, found, chunk = chunk.partition(marker)
            out.write(before)
            if found:
                in_thought = not in_thought
                out.write(DIM if in_thought else RESET + "\n")
        out.flush()
    if in_thought:
        out.write(RESET)
    out.write("\n")


def format_stats(s):
    return (f"[{s['gen_tokens']} tokens, {s['gen_tps']:.1f} tok/s, "
            f"ttft {s['ttft']:.2f}s ({s['prefill_tokens']} prefilled), "
            f"total {s['total']:.1f}s, context {s['context_tokens']} tokens, "
            f"peak {s['peak_mem_gb']:.1f} GB, stop={s['finish_reason']}]")


def add_common_args(parser):
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--system", default=SYSTEM_PROMPT, help="system prompt")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--think", action="store_true",
                        help="enable Gemma 4 thinking mode")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--quiet-stats", action="store_true")


def build_chat(args):
    if args.seed is not None:
        mx.random.seed(args.seed)
    model, tokenizer = load(args.model)
    return Chat(model, tokenizer, args.system, max_tokens=args.max_tokens,
                temp=args.temp, top_p=args.top_p, top_k=args.top_k,
                thinking=args.think)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_common_args(parser)
    args = parser.parse_args()

    print(f"Loading {args.model} ...", flush=True)
    chat = build_chat(args)
    print("Ready. /reset to start over, /quit to exit.\n")

    while True:
        try:
            user = input("you> ").strip()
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

        print("gemma> ", end="", flush=True)
        try:
            print_stream(chat.send(user))
        except KeyboardInterrupt:
            # Drop the unanswered user turn so history stays consistent.
            print("\n(interrupted)")
            chat.messages.pop()
            continue
        if not args.quiet_stats:
            print(DIM + format_stats(chat.last_stats) + RESET)
        print()


if __name__ == "__main__":
    main()
