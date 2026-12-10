"""Play a scripted multi-turn conversation through ChatSession and time it.

    python demo.py                 # thinking mode, as Qwen3 runs by default
    python demo.py --no-think      # non-thinking mode
    python demo.py --seed 0        # reproducible sampling
"""

import time

import mlx.core as mx

from chat import DIM, RESET, ChatSession, StreamPrinter, format_stats, parse_args

# A realistic working session: each turn builds on earlier answers,
# so the model has to use the conversation history.
CONVERSATION = [
    "I have a Flask app that serves a JSON API backed by Postgres. Response times "
    "went from ~50 ms to over 2 s after our users table grew to about 3 million rows. "
    "The slow endpoint is GET /users?email=... which does "
    "`User.query.filter_by(email=email).first()`. What are the most likely causes, "
    "and how should I investigate?",

    "You were right, EXPLAIN ANALYZE shows a sequential scan on users. There's no index "
    "on email. How do I add one without locking the table in production? We use "
    "Alembic for migrations.",

    "Emails are stored with mixed case and some users type them in uppercase when they "
    "log in. Does that change which index I should create, and what do I need to change "
    "in the query?",

    "Write the final Alembic migration for that, plus the updated SQLAlchemy query.",

    "Great. Summarize what we changed and why in a few bullet points I can paste into "
    "the pull request description.",
]


def main():
    args = parse_args("Run a scripted conversation with Qwen3-8B and time it.")
    if args.seed is not None:
        mx.random.seed(args.seed)

    t0 = time.perf_counter()
    chat = ChatSession(args.model, args.system, thinking=False,
                       max_tokens=args.max_tokens)
    load_s = time.perf_counter() - t0
    print(f"Loaded {args.model} in {load_s:.1f}s "
          f"(thinking {'off' if args.no_think else 'on'})\n")

    all_stats = []
    t_conv = time.perf_counter()
    for i, user in enumerate(CONVERSATION, 1):
        print(f"=== Turn {i}/{len(CONVERSATION)} ===")
        print(f"You: {user}\n")
        print("Assistant: ", end="", flush=True)
        _, stats = chat.send(user, on_text=StreamPrinter())
        all_stats.append(stats)
        print(f"\n\n{DIM}{format_stats(stats)}{RESET}\n")
    conv_s = time.perf_counter() - t_conv

    gen_tokens = sum(s["generated_tokens"] for s in all_stats)
    gen_time = sum(s["total_s"] - s["ttft_s"] for s in all_stats)
    print("=== Summary ===")
    print(f"{'turn':>4} {'prompt':>7} {'prefill':>8} {'output':>7} {'TTFT s':>7} {'tok/s':>6} {'time s':>7}")
    for i, s in enumerate(all_stats, 1):
        print(f"{i:>4} {s['prompt_tokens']:>7} {s['prefilled_tokens']:>8} "
              f"{s['generated_tokens']:>7} {s['ttft_s']:>7.2f} {s['gen_tps']:>6.1f} {s['total_s']:>7.1f}")
    print(f"\nModel load:        {load_s:.1f}s")
    print(f"Conversation:      {conv_s:.1f}s over {len(all_stats)} turns")
    print(f"Generated tokens:  {gen_tokens} ({gen_tokens / gen_time:.1f} tok/s average decode)")
    print(f"Peak memory:       {max(s['peak_mem_gb'] for s in all_stats):.2f} GB")


if __name__ == "__main__":
    main()
