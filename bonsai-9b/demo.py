"""Play a scripted multi-turn conversation through the chat app, end to end.

    HF_HUB_OFFLINE=1 python demo.py [--think] [--seed 0]

Each turn streams to stdout like the interactive app; per-turn timings and a
summary go to stderr, so `python demo.py > transcript.md` keeps them separate.
"""

import argparse
import sys
import time

import mlx.core as mx

import bonsai
from chat import DEFAULT_SYSTEM, ChatSession

# A developer working through a small project with the assistant. Later turns
# lean on earlier answers, so the history has to carry across turns.
CONVERSATION = [
    "I'm writing a small Python CLI to track my personal expenses. Each expense has "
    "a date, an amount, a category and an optional note. What's a sensible way to "
    "structure the project? Keep it simple, I don't want a framework.",

    "Let's store the data in SQLite rather than a JSON file. Can you write the "
    "storage module: create the table if needed, add an expense, and list expenses "
    "for a given month?",

    "Now add a `summary` command that prints the total spent per category for a "
    "month, sorted from highest to lowest. Use argparse, and reuse the storage "
    "module you just wrote.",

    "Amounts are coming out like 12.300000000000001. What's going on, and how "
    "should I fix it properly in both the schema and the code?",

    "Write a few pytest tests for the storage module. Use an in-memory database "
    "so the tests don't touch my real data.",

    "Thanks. Quickly recap the final file layout and what each file does, so I "
    "can put it in the README.",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--think", action="store_true", help="use reasoning mode")
    parser.add_argument("--seed", type=int, default=None, help="random seed for reproducible sampling")
    args = parser.parse_args()

    if args.seed is not None:
        mx.random.seed(args.seed)

    t0 = time.perf_counter()
    model, tokenizer = bonsai.load()
    load_time = time.perf_counter() - t0
    log = lambda *a: print(*a, file=sys.stderr, flush=True)
    log(f"model loaded in {load_time:.1f}s")

    chat = ChatSession(model, tokenizer, DEFAULT_SYSTEM, think=args.think)
    turns = []
    for i, user in enumerate(CONVERSATION, 1):
        print(f"\n## Turn {i}\n\n**User:** {user}\n\n**Assistant:** ", end="", flush=True)
        in_think = False
        for kind, text in chat.send(user):
            if kind == "think" and not in_think:
                print("\n<think>\n", end="")
                in_think = True
            elif kind == "answer" and in_think:
                print("\n</think>\n\n", end="")
                in_think = False
            print(text, end="", flush=True)
        print()
        s = chat.stats
        turns.append(s)
        log(f"[turn {i}: prefill {s.prompt_tokens} tok (+{s.cached_tokens} cached), "
            f"first token {s.ttft:.2f}s, {s.generated_tokens} tok at {s.gen_tps:.1f} tok/s, "
            f"{s.total:.1f}s, {s.finish_reason}]")

    total = time.perf_counter() - t0
    gen = sum(s.generated_tokens for s in turns)
    gen_time = sum(s.total - s.ttft for s in turns)
    log("\n=== summary ===")
    log(f"turns:              {len(turns)}")
    log(f"model load:         {load_time:.1f}s")
    log(f"generated tokens:   {gen}")
    log(f"mean decode speed:  {gen / gen_time:.1f} tok/s")
    log(f"mean first token:   {sum(s.ttft for s in turns) / len(turns):.2f}s")
    log(f"final context:      {len(chat._render(False))} tokens")
    log(f"peak memory:        {mx.get_peak_memory() / 1e9:.2f} GB")
    log(f"wall time:          {total:.1f}s")


if __name__ == "__main__":
    main()
