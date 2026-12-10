"""Multi-turn terminal chat with Ternary Bonsai 9B (2-bit) on MLX.

    HF_HUB_OFFLINE=1 python chat.py [--think] [--system "..."]

Commands: /reset clears the conversation, /think toggles reasoning mode, /quit exits.
"""

import argparse
import copy
import sys
import time
from dataclasses import dataclass

import mlx.core as mx
from mlx_lm import stream_generate
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_logits_processors, make_sampler

import backcountry
import bonsai

DEFAULT_SYSTEM = (
    "You are a helpful, knowledgeable assistant. Answer clearly and accurately. "
    "Match the length of your answer to the question: brief for simple questions, "
    "detailed with examples or code when the user asks for depth. Use Markdown "
    "where it helps readability."
)

# Qwen3.5's recommended sampling for each mode (the pack's generation_config.json
# carries the thinking-mode values).
SAMPLING = {
    False: dict(temp=0.7, top_p=0.8, top_k=20, presence_penalty=1.5, max_tokens=2048),
    True: dict(temp=1.0, top_p=0.95, top_k=20, presence_penalty=1.5, max_tokens=2048),
}

PREFILL_CHUNK = 2048


@dataclass
class TurnStats:
    prompt_tokens: int = 0       # tokens actually prefilled this turn (after cache reuse)
    cached_tokens: int = 0       # tokens reused from the previous turn's cache
    generated_tokens: int = 0
    ttft: float = 0.0            # seconds from send() to first generated token
    gen_tps: float = 0.0
    total: float = 0.0
    finish_reason: str = ""


class ChatSession:
    """Keeps the message history and a KV/state cache that carries across turns.

    Qwen3.5 mixes full attention (trimmable KV cache) with Gated DeltaNet layers
    whose recurrent state cannot be rewound. And the chat template re-renders past
    assistant turns differently from how they were generated (the empty
    <think></think> block is dropped). So rather than appending to the live
    cache, we snapshot it right after prefilling the conversation up to the
    latest user message. That snapshot is always an exact token prefix of the
    next turn's prompt, so each turn only prefills the last reply plus the new
    user message instead of the whole conversation.
    """

    def __init__(self, model, tokenizer, system_prompt=DEFAULT_SYSTEM, think=False):
        self.model, self.tokenizer = model, tokenizer
        self.system_prompt = system_prompt
        self.think = think
        self.reset()

    def reset(self):
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self._cache, self._cached_tokens = None, []

    def _render(self, add_generation_prompt):
        return self.tokenizer.apply_chat_template(
            self.messages,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=self.think,
        )

    def _prefill(self, tokens, cache):
        for i in range(0, len(tokens), PREFILL_CHUNK):
            self.model(mx.array(tokens[i : i + PREFILL_CHUNK])[None], cache=cache)
            mx.eval([c.state for c in cache])

    @backcountry.tune
    def send(self, user_text):
        """Stream the reply as (kind, text) chunks, kind is "think" or "answer".

        The assistant message is added to the history when the generator finishes
        or is closed early (e.g. Ctrl-C), so a partial reply is kept.
        """
        start = time.perf_counter()
        self.stats = stats = TurnStats()
        self.messages.append({"role": "user", "content": user_text})

        history = self._render(add_generation_prompt=False)
        prompt = self._render(add_generation_prompt=True)
        assert prompt[: len(history)] == history

        n = len(self._cached_tokens)
        if self._cache is not None and history[:n] == self._cached_tokens:
            cache = self._cache
        else:
            cache, n = make_prompt_cache(self.model), 0
        self._prefill(history[n:], cache)
        self._cache, self._cached_tokens = copy.deepcopy(cache), history
        stats.cached_tokens, stats.prompt_tokens = n, len(prompt) - n

        cfg = SAMPLING[self.think]
        sampler = make_sampler(temp=cfg["temp"], top_p=cfg["top_p"], top_k=cfg["top_k"])
        processors = make_logits_processors(presence_penalty=cfg["presence_penalty"])

        thinking = self.think  # the prompt already opened <think>
        reasoning, answer = [], []
        try:
            for r in stream_generate(
                self.model, self.tokenizer, prompt[len(history):],
                max_tokens=cfg["max_tokens"], sampler=sampler,
                logits_processors=processors, prompt_cache=cache,
            ):
                if r.generation_tokens == 1:
                    stats.ttft = time.perf_counter() - start
                stats.generated_tokens, stats.gen_tps = r.generation_tokens, r.generation_tps
                stats.finish_reason = r.finish_reason or ""
                text = r.text
                if thinking and "</think>" in text:
                    head, text = text.split("</think>", 1)
                    if head:
                        reasoning.append(head)
                        yield "think", head
                    thinking = False
                    text = text.lstrip("\n")
                if not text:
                    continue
                (reasoning if thinking else answer).append(text)
                yield ("think" if thinking else "answer"), text
        finally:
            stats.total = time.perf_counter() - start
            self.messages.append({"role": "assistant", "content": "".join(answer).strip()})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", default=DEFAULT_SYSTEM, help="system prompt")
    parser.add_argument("--think", action="store_true", help="start with reasoning mode on")
    args = parser.parse_args()

    try:
        import readline  # noqa: F401  (line editing and history for input())
    except ImportError:
        pass

    print("Loading model...", file=sys.stderr)
    model, tokenizer = bonsai.load()
    chat = ChatSession(model, tokenizer, args.system, think=args.think)
    dim, reset = ("\033[2m", "\033[0m") if sys.stdout.isatty() else ("", "")
    print("Ready. /reset, /think, /quit\n", file=sys.stderr)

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
        if user == "/think":
            chat.think = not chat.think
            print(f"(reasoning {'on' if chat.think else 'off'})\n")
            continue

        print("bonsai> ", end="", flush=True)
        reply = chat.send(user)
        last = None
        try:
            for kind, text in reply:
                if kind != last and last == "think":
                    print(reset + "\n", end="")
                if kind != last and kind == "think":
                    print(dim, end="")
                print(text, end="", flush=True)
                last = kind
        except KeyboardInterrupt:
            reply.close()
            print(reset + " [stopped]", end="")
        print(reset)
        s = chat.stats
        print(f"{dim}[{s.generated_tokens} tok, {s.gen_tps:.1f} tok/s, "
              f"first token {s.ttft:.2f}s]{reset}\n", file=sys.stderr)


if __name__ == "__main__":
    main()
