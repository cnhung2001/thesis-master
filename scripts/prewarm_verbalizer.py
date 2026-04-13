"""
Pre-warm the verbalization cache for all triples in the ontology.
After this runs, inference with --verbalizer openai only needs scorer API calls.

Usage:
    python scripts/prewarm_verbalizer.py
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.verbalizer import OpenAIVerbalizer, CachedVerbalizer


def main():
    with open(config.TRIPLES_PATH, encoding="utf-8") as f:
        triples = json.load(f)   # list of [head, relation, tail]

    verb_inner = OpenAIVerbalizer(config.OPENAI_MODEL)
    verbalizer = CachedVerbalizer(verb_inner, config.VERBALIZE_CACHE)

    total = len(triples)
    print(f"Pre-warming {total} triples -> {config.VERBALIZE_CACHE}")
    print(f"  Model: {config.OPENAI_MODEL}  |  throttle: {verb_inner._min_interval}s/call")
    print(f"  Estimated (cold): {total * verb_inner._min_interval / 60:.0f} min\n")

    cached = 0
    called = 0
    for i, (head, relation, tail) in enumerate(triples, 1):
        key = hashlib.md5(f"{head}|{relation}|{tail}".encode()).hexdigest()
        if key in verbalizer.cache:
            cached += 1
            if i % 50 == 0:
                print(f"  [{i:>3}/{total}] cached={cached} called={called}", flush=True)
            continue

        result = verbalizer.verbalize(head, relation, tail, sentence="")
        called += 1
        if called % 10 == 0 or i % 50 == 0:
            print(f"  [{i:>3}/{total}] cached={cached} called={called}  last: {result[:60]}", flush=True)

    verbalizer.flush()
    print(f"\nDone. cached={cached}  new calls={called}")
    print(f"Cache saved to {config.VERBALIZE_CACHE}")


if __name__ == "__main__":
    main()
