"""Play a scripted multi-turn conversation through the chat app, end to end.

    time python demo.py
    python demo.py --seed 0 --think

Later turns refer back to earlier answers, so this also exercises history.
"""

import argparse
import time

from chat import DIM, RESET, add_common_args, build_chat, format_stats, print_stream

CONVERSATION = [
    "I run a small Flask API on a single VPS and some clients are hammering "
    "it. What are my options for rate limiting, and which would you pick "
    "for a setup like mine?",

    "Let's go with your recommendation. Can you write it for me? Limit each "
    "API key to 100 requests per minute and return a proper 429 with a "
    "Retry-After header.",

    "We're probably going to add a second server behind a load balancer "
    "next quarter. What breaks in the code you just wrote, and how should I "
    "change it?",

    "How would I write tests for the Redis version without needing a real "
    "Redis server in CI?",

    "One more thing: our paying customers should get 1000 requests per "
    "minute instead of 100. What's the cleanest way to fit that into what "
    "we have?",

    "Great. Give me a short checklist of everything we decided in this "
    "conversation so I can paste it into our ticket.",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_common_args(parser)
    args = parser.parse_args()

    t0 = time.perf_counter()
    chat = build_chat(args)
    load_time = time.perf_counter() - t0
    print(f"Loaded {args.model} in {load_time:.1f}s\n")

    stats = []
    for i, user in enumerate(CONVERSATION, 1):
        print(f"--- turn {i}/{len(CONVERSATION)} ---")
        print(f"you> {user}\n")
        print("gemma> ", end="", flush=True)
        print_stream(chat.send(user))
        stats.append(chat.last_stats)
        if not args.quiet_stats:
            print(DIM + format_stats(chat.last_stats) + RESET)
        print()

    total = time.perf_counter() - t0
    gen_tokens = sum(s["gen_tokens"] for s in stats)
    gen_time = sum(s["total"] for s in stats)
    print("=== summary ===")
    print(f"turns:            {len(stats)}")
    print(f"model load:       {load_time:.1f}s")
    print(f"generated tokens: {gen_tokens}")
    print(f"chat time:        {gen_time:.1f}s "
          f"({gen_tokens / gen_time:.1f} tok/s end to end)")
    print(f"mean ttft:        {sum(s['ttft'] for s in stats) / len(stats):.2f}s")
    print(f"final context:    {stats[-1]['context_tokens']} tokens")
    print(f"peak memory:      {max(s['peak_mem_gb'] for s in stats):.1f} GB")
    print(f"wall time:        {total:.1f}s")


if __name__ == "__main__":
    main()
