"""
Quick end-to-end test on a small data subset.
Dùng để kiểm tra toàn bộ pipeline chạy đúng trước khi chạy full experiments.

Usage:
    python scripts/quick_test.py [--n-train 200] [--n-test 20]
"""
import argparse
import json
import os
import sys
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.utils import load_instances, set_seed, compute_metrics
from src.encoder import InstanceEncoder
from src.ontology_query import AdaptiveOntologyQuery
from src.verbalizer import GeminiVerbalizer, OpenAIVerbalizer, TemplateVerbalizer, CachedVerbalizer
from src.prompt_builder import PromptBuilder
from src.scorer import CandidateFilter, GeminiScorer, OpenAIScorer, OpenAIListwiseScorer
from src.predictor import OntologyPromptPredictor


def run(n_train: int = 200, n_test: int = 20, verbalizer_type: str = "gemini"):
    set_seed(42)
    print(f"\n{'='*55}")
    print(f"Quick Test  |  n_train={n_train}  n_test={n_test}  verbalizer={verbalizer_type}")
    print(f"{'='*55}\n")

    # ---- Load data subsets ----
    all_train = load_instances(os.path.join(config.PROCESSED_DIR, "train.json"))
    all_test  = load_instances(os.path.join(config.PROCESSED_DIR, "test.json"))

    # Stratified sample for train: pick instances covering as many types as possible
    rng = random.Random(42)
    from collections import defaultdict
    by_type = defaultdict(list)
    for inst in all_train:
        by_type[inst["event_type"]].append(inst)

    train_subset = []
    per_type = max(1, n_train // len(by_type))
    for items in by_type.values():
        train_subset.extend(rng.sample(items, min(per_type, len(items))))
    train_subset = train_subset[:n_train]

    # Test subset: stratified too
    by_type_test = defaultdict(list)
    for inst in all_test:
        by_type_test[inst["event_type"]].append(inst)
    test_subset = []
    per_type_test = max(1, n_test // len(by_type_test))
    for items in by_type_test.values():
        test_subset.extend(rng.sample(items, min(per_type_test, len(items))))
    test_subset = rng.sample(test_subset, min(n_test, len(test_subset)))

    print(f"Train subset : {len(train_subset)} instances, "
          f"{len(set(i['event_type'] for i in train_subset))} types")
    print(f"Test  subset : {len(test_subset)} instances, "
          f"{len(set(i['event_type'] for i in test_subset))} types\n")

    # ---- Build pipeline ----
    print("Loading RoBERTa encoder ...")
    encoder = InstanceEncoder(config.ENCODER_MODEL, config.MAX_SEQ_LENGTH)

    filt = CandidateFilter()
    if os.path.exists(config.PROTOTYPES_PATH):
        print(f"Loading pre-computed prototypes from {config.PROTOTYPES_PATH} ...")
        filt.load(config.PROTOTYPES_PATH)
    else:
        print("Computing prototypes from train subset ...")
        filt.build_prototypes(train_subset, encoder)

    print("Building ontology index ...")
    onto_query = AdaptiveOntologyQuery.from_file(config.TRIPLES_PATH, encoder)

    if verbalizer_type == "openai":
        verb_inner = OpenAIVerbalizer(config.OPENAI_MODEL)
        scorer     = OpenAIListwiseScorer(config.OPENAI_MODEL)
    elif verbalizer_type == "gemini":
        verb_inner = GeminiVerbalizer(config.GEMINI_MODEL)
        scorer     = OpenAIListwiseScorer(config.OPENAI_MODEL)
    else:  # template
        verb_inner = TemplateVerbalizer()
        scorer     = OpenAIListwiseScorer(config.OPENAI_MODEL)

    verbalizer = CachedVerbalizer(verb_inner, config.VERBALIZE_CACHE)
    builder    = PromptBuilder.from_file(config.DEFINITIONS_PATH)

    predictor = OntologyPromptPredictor(
        encoder=encoder,
        candidate_filter=filt,
        onto_query=onto_query,
        verbalizer=verbalizer,
        prompt_builder=builder,
        scorer=scorer,
        k_triples=config.K_TRIPLES,
        top_n_candidates=config.TOP_N_CANDIDATES,
    )

    # ---- Run inference ----
    print(f"\nRunning inference on {len(test_subset)} test instances ...\n")
    y_true, y_pred = [], []
    correct = 0

    for i, inst in enumerate(test_subset):
        result = predictor.predict(
            inst["event_mention"],
            inst["trigger"],
            inst["trigger_pos_start"],
        )
        gold = inst["event_type"]
        pred = result["predicted"]
        y_true.append(gold)
        y_pred.append(pred)
        ok = "OK" if pred == gold else "WRONG"
        if pred == gold:
            correct += 1

        print(f"[{i+1:02d}/{len(test_subset)}] {ok}")
        print(f"  Sentence : {inst['event_mention'][:70]}...")
        print(f"  Trigger  : '{inst['trigger']}'")
        print(f"  Gold     : {gold}")
        print(f"  Predicted: {pred}")
        top3 = sorted(result["scores"].items(), key=lambda x: -x[1])[:3]
        print(f"  Top-3    : {[(t, f'{s:.2f}') for t, s in top3]}")
        print()

    # ---- Metrics ----
    metrics = compute_metrics(y_true, y_pred)
    print(f"{'='*55}")
    print(f"Accuracy  : {correct}/{len(test_subset)} = {correct/len(test_subset)*100:.1f}%")
    print(f"micro_f1  : {metrics['micro_f1']*100:.2f}")
    print(f"macro_f1  : {metrics['macro_f1']*100:.2f}")
    print(f"{'='*55}")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out = os.path.join(config.RESULTS_DIR, "quick_test.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "n_train": n_train, "n_test": len(test_subset),
            "verbalizer": verbalizer_type, "metrics": metrics,
            "detail": [{"gold": g, "pred": p} for g, p in zip(y_true, y_pred)],
        }, f, ensure_ascii=False, indent=2)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-train",    type=int, default=200)
    parser.add_argument("--n-test",     type=int, default=20)
    parser.add_argument("--verbalizer", default="openai",
                        choices=["openai", "gemini", "template"])
    args = parser.parse_args()
    run(args.n_train, args.n_test, args.verbalizer)
