"""
Zero-shot evaluation: test on event types UNSEEN during training.

Split 100 types -> 80 train / 10 val / 10 test (seed=42, shuffled).
- Prototypes built only from 80 train-type instances.
- Test instances come from 10 unseen test types.
- Candidate set = the 10 unseen types (always) — the model has never seen
  training instances for these types but CAN use their definitions + ontology triples.

Usage:
    python experiments/run_zeroshot.py [--verbalizer template|openai]
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.utils import load_instances, set_seed, compute_metrics
from src.encoder import InstanceEncoder
from src.ontology_query import AdaptiveOntologyQuery
from src.verbalizer import TemplateVerbalizer, OpenAIVerbalizer, CachedVerbalizer
from src.prompt_builder import PromptBuilder
from src.scorer import CandidateFilter, OpenAIListwiseScorer
from src.predictor import _sanitize


def p(*a, **kw):
    kw.setdefault("flush", True)
    print(*a, **kw)


def get_type_split(all_types, seed=42):
    rng = random.Random(seed)
    shuffled = list(all_types)
    rng.shuffle(shuffled)
    return (set(shuffled[:80]),          # train types
            set(shuffled[80:90]),         # val types (future use)
            set(shuffled[90:]))           # test types (unseen)


def run(verbalizer_type="template", out_dir=None):
    set_seed(config.ZEROSHOT_SEED)
    out_dir = out_dir or os.path.join(config.RESULTS_DIR, "zeroshot")
    os.makedirs(out_dir, exist_ok=True)

    p(f"\n{'='*72}")
    p(f"Zero-shot  |  verbalizer={verbalizer_type}")
    p(f"Type split: {config.ZEROSHOT_TRAIN_N} train / "
      f"{config.ZEROSHOT_VAL_N} val / {config.ZEROSHOT_TEST_N} test (seed={config.ZEROSHOT_SEED})")
    p(f"{'='*72}\n")

    train_all = load_instances(os.path.join(config.PROCESSED_DIR, "train.json"))
    test_all  = load_instances(os.path.join(config.PROCESSED_DIR, "test.json"))

    all_types = sorted(set(i["event_type"] for i in train_all))
    train_types, val_types, test_types = get_type_split(all_types, config.ZEROSHOT_SEED)
    unseen_types = sorted(test_types)

    p(f"Unseen test types ({len(unseen_types)}):")
    for t in unseen_types:
        p(f"  {t}")

    # Filter instances
    train_known  = [i for i in train_all if i["event_type"] in train_types]
    test_unseen  = [i for i in test_all  if i["event_type"] in test_types]

    p(f"\nTrain instances (80 known types): {len(train_known):,}")
    p(f"Test  instances (10 unseen types): {len(test_unseen):,}\n")

    p("Loading components ...")
    encoder    = InstanceEncoder(config.ENCODER_MODEL, config.MAX_SEQ_LENGTH)
    onto_query = AdaptiveOntologyQuery.from_file(config.TRIPLES_PATH, encoder)
    verb_inner = OpenAIVerbalizer(config.OPENAI_MODEL) if verbalizer_type == "openai" \
                 else TemplateVerbalizer()
    verbalizer = CachedVerbalizer(verb_inner, config.VERBALIZE_CACHE)
    builder    = PromptBuilder.from_file(config.DEFINITIONS_PATH)
    scorer     = OpenAIListwiseScorer(config.OPENAI_MODEL)

    # Build prototypes from known types only
    filt = CandidateFilter()
    filt.build_prototypes(train_known, encoder)

    p(f"Starting zero-shot inference on {len(test_unseen)} instances ...\n")

    preds, golds = [], []
    t_start = time.time()

    for idx, inst in enumerate(test_unseen, 1):
        sentence = _sanitize(inst["event_mention"])
        trigger  = _sanitize(inst["trigger"])

        enc = encoder.encode(sentence, inst["trigger_pos_start"])

        # Verbalize triples for each unseen type
        verbalized = {}
        for et in unseen_types:
            triples = onto_query.query(enc["cls_vec"], et, k=config.K_TRIPLES)
            verbalized[et] = [
                verbalizer.verbalize(h, r, t, sentence)
                for h, r, t in triples
            ]

        # Score: candidates = all 10 unseen types (no prototype filter)
        scores = scorer.rank(
            sentence=sentence,
            trigger=trigger,
            candidates=unseen_types,
            definitions=builder.definitions,
            verbalized_per_candidate=verbalized,
        )

        predicted = max(scores, key=scores.get)
        preds.append(predicted)
        golds.append(inst["event_type"])

        ok = "OK" if predicted == inst["event_type"] else "--"
        p(f"[{idx:>4}/{len(test_unseen)}] {ok}  {inst['event_type']:<35s}"
          f"-> {predicted:<35s}  ({time.time()-t_start:.0f}s total)")

    metrics = compute_metrics(golds, preds)
    p(f"\n{'='*72}")
    p("ZERO-SHOT RESULTS")
    p(f"  micro_f1 : {metrics['micro_f1']*100:.2f}%")
    p(f"  macro_f1 : {metrics['macro_f1']*100:.2f}%")
    p(f"  macro_p  : {metrics['macro_precision']*100:.2f}%")
    p(f"  macro_r  : {metrics['macro_recall']*100:.2f}%")
    p(f"{'='*72}")

    # Per-type breakdown
    from collections import defaultdict
    by_type = defaultdict(lambda: {"correct": 0, "total": 0})
    for g, pr in zip(golds, preds):
        by_type[g]["total"] += 1
        if g == pr:
            by_type[g]["correct"] += 1

    p("\nPer-type accuracy:")
    for t in unseen_types:
        s = by_type[t]
        acc = s["correct"] / s["total"] * 100 if s["total"] else 0
        p(f"  {t:<40s}: {s['correct']}/{s['total']} = {acc:.1f}%")

    out = os.path.join(out_dir, f"zeroshot_{verbalizer_type}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "verbalizer":   verbalizer_type,
            "unseen_types": unseen_types,
            "train_types":  sorted(train_types),
            "metrics":      metrics,
            "per_type":     dict(by_type),
            "predictions":  preds,
            "golds":        golds,
        }, f, ensure_ascii=False, indent=2)
    p(f"\nSaved -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbalizer", default="template",
                        choices=["template", "openai"])
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    run(args.verbalizer, args.out_dir)
