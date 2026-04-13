"""
Pre-compute prototype vectors for all event types from training data.

Run after prepare_data.py:
    python scripts/compute_prototypes.py

Generates:
    data/prototypes.pt    — dict mapping event_type → mean trigger_vec tensor
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.utils import load_instances, set_seed
from src.encoder import InstanceEncoder
from src.scorer import CandidateFilter


if __name__ == "__main__":
    set_seed(config.RANDOM_SEED)

    print("Loading training instances …")
    train = load_instances(os.path.join(config.PROCESSED_DIR, "train.json"))
    print(f"  {len(train):,} instances, "
          f"{len(set(i['event_type'] for i in train))} event types")

    print(f"\nLoading encoder: {config.ENCODER_MODEL} …")
    encoder = InstanceEncoder(config.ENCODER_MODEL, config.MAX_SEQ_LENGTH)

    print("\nBuilding prototypes …")
    filt = CandidateFilter()
    filt.build_prototypes(train, encoder)

    os.makedirs(os.path.dirname(config.PROTOTYPES_PATH), exist_ok=True)
    filt.save(config.PROTOTYPES_PATH)
    print(f"\nSaved prototypes → {config.PROTOTYPES_PATH}")
