"""
Data preparation script.

Run once before any experiments:
    python scripts/prepare_data.py

Generates:
    data/processed/train.json       — flat list of training instances
    data/processed/val.json         — flat list of validation instances
    data/processed/test.json        — flat list of test instances
    data/ontology/triples.json      — type-level triples [head, rel, tail]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ---------------------------------------------------------------------------
# 1. Flatten raw dataset files
# ---------------------------------------------------------------------------

def flatten(raw_path: str) -> list:
    with open(raw_path, encoding="utf-8") as f:
        raw = json.load(f)
    instances = []
    for event_type, items in raw.items():
        for item in items:
            inst = dict(item)
            tp = inst["trigger_pos"]
            inst["trigger_pos_start"] = tp[0] if isinstance(tp, list) else int(tp)
            instances.append(inst)
    return instances


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    print(f"  Saved {len(obj):,} instances to {path}")


# ---------------------------------------------------------------------------
# 2. Build type-level triples from event_relation.json
# ---------------------------------------------------------------------------

def build_triples(rel_path: str) -> list:
    """
    Convert OntoEvent's event_relation.json into a deduplicated list of
    type-level triples [[head_type, relation, tail_type], ...].

    Relations in the file:
      COSUPER, SUBSUPER, SUPERSUB  → already type-level [str, str] pairs
      BEFORE, AFTER, CAUSE, CAUSEDBY, EQUAL → instance-level pairs;
          extract event_type from each instance
    """
    with open(rel_path, encoding="utf-8") as f:
        rel = json.load(f)

    type_level_rels = {"COSUPER", "SUBSUPER", "SUPERSUB"}
    triples_set = set()

    for relation, pairs in rel.items():
        for pair in pairs:
            if relation in type_level_rels:
                # pair = [head_type_str, tail_type_str]
                h, t = pair[0], pair[1]
            else:
                # pair = [instance_dict1, instance_dict2]
                h = pair[0]["event_type"]
                t = pair[1]["event_type"]

            if h != t:
                triples_set.add((h, relation, t))

    triples = [list(triple) for triple in sorted(triples_set)]
    return triples


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Preparing processed dataset splits ===")
    train = flatten(config.RAW_TRAIN)
    val   = flatten(config.RAW_VAL)
    test  = flatten(config.RAW_TEST)

    save_json(train, os.path.join(config.PROCESSED_DIR, "train.json"))
    save_json(val,   os.path.join(config.PROCESSED_DIR, "val.json"))
    save_json(test,  os.path.join(config.PROCESSED_DIR, "test.json"))

    print("\n=== Building type-level ontology triples ===")
    triples = build_triples(config.RAW_REL)
    save_json(triples, config.TRIPLES_PATH)
    print(f"  Total triples: {len(triples)}")

    # Quick sanity check
    print("\n=== Sanity check ===")
    print(f"  Train: {len(train):,}")
    print(f"  Val:   {len(val):,}")
    print(f"  Test:  {len(test):,}")
    print(f"  Event types in train: {len(set(i['event_type'] for i in train))}")
    print("  Sample triple:", triples[0])
    print("Done.")
