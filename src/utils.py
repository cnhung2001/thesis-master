"""Shared utilities: seeding, metrics, data loading."""
import json
import os
import random
import numpy as np
import torch
from sklearn.metrics import precision_score, recall_score, f1_score


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "micro_f1":        f1_score(y_true, y_pred, average="micro", zero_division=0),
        "macro_f1":        f1_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall":    recall_score(y_true, y_pred, average="macro", zero_division=0),
    }


def load_instances(path: str) -> list:
    """Load a flat list of instance dicts from a processed JSON file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def flatten_raw_dataset(raw_path: str) -> list:
    """
    Flatten an OntoEvent raw dict-of-lists file into a flat list.
    Each instance gets a 'trigger_pos_start' (int) field added.
    """
    with open(raw_path, encoding="utf-8") as f:
        raw = json.load(f)
    instances = []
    for event_type, items in raw.items():
        for item in items:
            item = dict(item)
            # trigger_pos is [start, end] — keep both, expose start as int
            tp = item["trigger_pos"]
            item["trigger_pos_start"] = tp[0] if isinstance(tp, list) else int(tp)
            instances.append(item)
    return instances


def sample_fewshot(instances: list, ratio: float, seed: int) -> list:
    """Sample a fraction of instances per event type (stratified)."""
    from collections import defaultdict
    rng = random.Random(seed)
    by_type = defaultdict(list)
    for inst in instances:
        by_type[inst["event_type"]].append(inst)
    result = []
    for items in by_type.values():
        k = max(1, int(len(items) * ratio))
        result.extend(rng.sample(items, min(k, len(items))))
    return result


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
