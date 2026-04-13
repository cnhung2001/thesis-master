"""
Create a stratified test subset: N instances per event type.
Saves to data/processed/test_small.json.

Usage:
    python scripts/make_small_test.py [--per-type 3] [--seed 42]
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def main(per_type: int = 3, seed: int = 42):
    random.seed(seed)

    test_path = os.path.join(config.PROCESSED_DIR, "test.json")
    with open(test_path, encoding="utf-8") as f:
        all_instances = json.load(f)

    by_type = defaultdict(list)
    for inst in all_instances:
        by_type[inst["event_type"]].append(inst)

    sampled = []
    for etype, insts in sorted(by_type.items()):
        chosen = random.sample(insts, min(per_type, len(insts)))
        sampled.extend(chosen)

    random.shuffle(sampled)

    out_path = os.path.join(config.PROCESSED_DIR, "test_small.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(sampled, f, ensure_ascii=False, indent=2)

    print(f"Created {out_path}")
    print(f"  {len(by_type)} event types × up to {per_type} instances = {len(sampled)} total")
    type_counts = {et: len(v) for et, v in by_type.items()}
    rare = [et for et, c in type_counts.items() if c < per_type]
    if rare:
        print(f"  {len(rare)} types with fewer than {per_type} test instances: {rare}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-type", type=int, default=3)
    parser.add_argument("--seed",     type=int, default=42)
    args = parser.parse_args()
    main(args.per_type, args.seed)
