"""Play a scripted multi-turn image conversation end to end and time it.

Usage:
    python demo.py
    python demo.py --think
"""

import argparse
import time
from pathlib import Path

from chat import MODEL, VisionChat, format_stats

IMAGES = Path(__file__).parent / "images"

# (image or None, user message). An image starts a new topic; None is a follow-up.
CONVERSATION = [
    (IMAGES / "times_square.jpg",
     "Just got back from a trip and found this on my phone. Where was this taken, "
     "and what's going on in the scene?"),
    (None,
     "Can you read any of the signs or brand names on the billboards?"),
    (None,
     "Does it look like day or night? And roughly what time of year, if you can tell?"),
    (IMAGES / "burger.jpg",
     "Grabbed lunch near there. What's in this burger, and about how many calories "
     "would you guess it is?"),
    (None,
     "I'm trying to eat a bit lighter. What would you swap or add to make it healthier "
     "without losing the point of a burger?"),
    (IMAGES / "monstera.jpg",
     "Also picked up this plant for my apartment. What is it, and how do I keep it happy?"),
    (None,
     "My only window faces north and doesn't get direct sun. Will it be OK there?"),
    (IMAGES / "alps_panorama.jpg",
     "Last one: a friend sent me this as a hint for where we're going hiking next "
     "summer. Any idea what region this could be, and what should I pack?"),
    (None,
     "Looking back at all the photos I've sent today, which place would be the most "
     "crowded and which the most peaceful? Quick ranking please."),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--think", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    chat = VisionChat(args.model, max_tokens=args.max_tokens, enable_thinking=args.think)
    load_time = time.perf_counter() - t0
    print(f"Loaded {args.model} in {load_time:.1f}s\n")

    all_stats = []
    t_conv = time.perf_counter()
    for i, (image, text) in enumerate(CONVERSATION, 1):
        attached = f" [image: {image.name}]" if image else ""
        print(f"--- turn {i}/{len(CONVERSATION)} ---")
        print(f"you>{attached} {text}")
        print("assistant> ", end="", flush=True)
        for chunk in chat.send(text, image=image):
            print(chunk, end="", flush=True)
        print()
        print(format_stats(chat.last_stats))
        print()
        all_stats.append(chat.last_stats)
    conv_time = time.perf_counter() - t_conv

    gen_tokens = sum(s.generation_tokens for s in all_stats)
    print("=== summary ===")
    print(f"model load:          {load_time:.1f}s")
    print(f"conversation:        {conv_time:.1f}s for {len(all_stats)} turns, "
          f"{len(chat.images)} images")
    print(f"generated tokens:    {gen_tokens} "
          f"(avg {gen_tokens / len(all_stats):.0f} per reply)")
    print(f"avg first token:     "
          f"{sum(s.time_to_first_token for s in all_stats) / len(all_stats):.2f}s")
    print(f"avg decode speed:    "
          f"{sum(s.generation_tps for s in all_stats) / len(all_stats):.1f} tok/s")
    print(f"final context:       {all_stats[-1].prompt_tokens + all_stats[-1].generation_tokens} tokens")
    print(f"peak memory:         {max(s.peak_memory_gb for s in all_stats):.2f} GB")


if __name__ == "__main__":
    main()
