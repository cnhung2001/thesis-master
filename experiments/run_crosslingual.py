"""
Cross-lingual evaluation: train/ontology on English, test on Vietnamese.

Experiments (all use zero-shot split: 10 unseen types, ~767 instances):
  vi-a : Vietnamese input + English ontology (cross-lingual transfer)
  vi-b : Vietnamese input + Vietnamese ontology (full localization)
  vi-c : Vietnamese input + no ontology (ablation baseline)

Comparison baseline:
  en-base : English input + English ontology (existing result from run_zeroshot_llm.py)

Usage:
    python experiments/run_crosslingual.py --experiment vi-a
    python experiments/run_crosslingual.py --experiment vi-b
    python experiments/run_crosslingual.py --experiment vi-c
    python experiments/run_crosslingual.py --experiment all
"""
import argparse
import io
import json
import os
import random
import sys
import codecs
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.utils import load_instances, compute_metrics
from src.encoder import InstanceEncoder
from src.ontology_query import AdaptiveOntologyQuery
from src.verbalizer import TemplateVerbalizer, OpenAIVerbalizer, CachedVerbalizer
from src.prompt_builder import PromptBuilder
from src.scorer import OpenAIListwiseScorer


def p(*a, **kw):
    kw.setdefault("flush", True)
    print(*a, **kw)


def _sanitize(text: str) -> str:
    return text.replace('"', "'").replace('\n', ' ').replace('\r', ' ').replace('\\', ' ')


def get_zeroshot_split():
    """Return (seen_types, val_types, unseen_test_types) using fixed seed."""
    with codecs.open(config.RAW_TEST, "r", "utf-8") as f:
        data = json.load(f)
    all_types = sorted(data.keys())
    rng = random.Random(config.ZEROSHOT_SEED)
    shuffled = all_types[:]
    rng.shuffle(shuffled)
    seen   = set(shuffled[:config.ZEROSHOT_TRAIN_N])
    val    = set(shuffled[config.ZEROSHOT_TRAIN_N:config.ZEROSHOT_TRAIN_N + config.ZEROSHOT_VAL_N])
    unseen = set(shuffled[config.ZEROSHOT_TRAIN_N + config.ZEROSHOT_VAL_N:])
    return seen, val, unseen


def run_experiment(experiment_id: str):
    """Run a single cross-lingual experiment."""
    out_dir = os.path.join(config.RESULTS_DIR, "crosslingual")
    os.makedirs(out_dir, exist_ok=True)

    # Experiment config
    experiments = {
        "vi-a": {
            "desc": "Vietnamese input + English ontology (cross-lingual)",
            "input_lang": "vi",
            "ontology_lang": "en",
            "use_ontology": True,
        },
        "vi-b": {
            "desc": "Vietnamese input + Vietnamese ontology (full localization)",
            "input_lang": "vi",
            "ontology_lang": "vi",
            "use_ontology": True,
        },
        "vi-c": {
            "desc": "Vietnamese input + no ontology (baseline)",
            "input_lang": "vi",
            "ontology_lang": None,
            "use_ontology": False,
        },
    }

    if experiment_id not in experiments:
        raise ValueError(f"Unknown experiment: {experiment_id}. Choose from: {list(experiments.keys())}")

    exp = experiments[experiment_id]
    onto_lang = exp["ontology_lang"] or "none"

    p(f"\n{'='*72}")
    p(f"Cross-lingual Experiment: {experiment_id.upper()}")
    p(f"  {exp['desc']}")
    p(f"{'='*72}\n")

    # Type split (same as English zero-shot)
    seen_types, val_types, unseen_types = get_zeroshot_split()
    unseen_list = sorted(unseen_types)
    p(f"Unseen types ({len(unseen_list)}): {unseen_list}\n")

    # Load Vietnamese test instances
    vi_test_path = config.VI_TEST_PATH
    if not os.path.exists(vi_test_path):
        raise FileNotFoundError(
            f"Vietnamese test data not found at {vi_test_path}\n"
            "Run: python scripts/translate_test_to_vi.py"
        )

    all_vi_test = load_instances(vi_test_path)
    test_instances = [inst for inst in all_vi_test if inst["event_type"] in unseen_types]
    total = len(test_instances)
    p(f"Vietnamese test instances (unseen types): {total:,}\n")

    if total == 0:
        p("ERROR: No Vietnamese test instances found for unseen types.")
        p("Make sure translate_test_to_vi.py translated the correct instances.")
        return

    # Select definitions file based on ontology language
    if exp["use_ontology"] and onto_lang == "vi":
        definitions_path = config.VI_DEFINITIONS_PATH
        cache_path = config.VERBALIZE_CACHE_VI
    else:
        definitions_path = config.DEFINITIONS_PATH
        cache_path = config.VERBALIZE_CACHE

    # Load components
    p("Loading components...")
    encoder    = InstanceEncoder(config.ENCODER_MODEL, config.MAX_SEQ_LENGTH)
    builder    = PromptBuilder.from_file(definitions_path, lang=onto_lang if exp["use_ontology"] else "en")

    onto_query = None
    verbalizer = None
    if exp["use_ontology"]:
        onto_query = AdaptiveOntologyQuery.from_file(config.TRIPLES_PATH, encoder)
        inner_verbalizer = OpenAIVerbalizer(config.OPENAI_MODEL, lang=onto_lang)
        verbalizer = CachedVerbalizer(inner_verbalizer, cache_path)

    scorer = OpenAIListwiseScorer(config.OPENAI_MODEL, lang=onto_lang if exp["use_ontology"] else "en")

    preds = []
    golds = []

    p(f"Running {experiment_id} inference on {total} instances...\n")
    t_start = time.time()

    for i, inst in enumerate(test_instances):
        sentence = _sanitize(inst["event_mention"])
        trigger  = _sanitize(inst["trigger"])
        gold     = inst["event_type"]

        # Build verbalized context for each candidate
        verbalized = {}
        if exp["use_ontology"] and onto_query is not None:
            # Use English sentence for embedding (BERT is English-only)
            en_sentence = inst.get("en_event_mention", sentence)
            en_trigger_pos = inst.get("trigger_pos_start", 0)
            enc = encoder.encode(en_sentence, en_trigger_pos)

            for et in unseen_list:
                triples = onto_query.query(enc["cls_vec"], et, k=config.K_TRIPLES)
                verbalized[et] = [
                    verbalizer.verbalize(h, r, t, sentence)
                    for h, r, t in triples
                ]
        else:
            # No ontology — empty verbalized context
            for et in unseen_list:
                verbalized[et] = []

        scores = scorer.rank(
            sentence=sentence,
            trigger=trigger,
            candidates=unseen_list,
            definitions=builder.definitions,
            verbalized_per_candidate=verbalized,
            gap=999,  # force standard ranking mode (not contrastive, which only compares top-2)
        )
        pred = max(scores, key=scores.get) if scores else unseen_list[0]

        preds.append(pred)
        golds.append(gold)

        ok = "OK" if pred == gold else "--"
        if (i + 1) % 20 == 0 or (i + 1) == total:
            elapsed = time.time() - t_start
            speed = elapsed / (i + 1)
            eta = speed * (total - i - 1)
            p(f"[{i+1:>4}/{total}] {ok}  {gold:<30} -> {pred:<30}  "
              f"({speed:.1f}s/inst, ETA {eta/60:.0f}min)")

    # Metrics
    metrics = compute_metrics(golds, preds)

    p(f"\n{'='*72}")
    p(f"RESULTS — {experiment_id.upper()}: {exp['desc']}")
    p(f"  micro_f1 = {metrics['micro_f1']*100:.2f}%")
    p(f"  macro_f1 = {metrics['macro_f1']*100:.2f}%")
    p(f"  macro_p  = {metrics['macro_precision']*100:.2f}%")
    p(f"  macro_r  = {metrics['macro_recall']*100:.2f}%")
    p(f"  Total: {total} instances, {sum(1 for g, p in zip(golds, preds) if g == p)} correct")
    p(f"{'='*72}")

    # Per-type accuracy
    per_type = {}
    for g, pr in zip(golds, preds):
        if g not in per_type:
            per_type[g] = {"correct": 0, "total": 0}
        per_type[g]["total"] += 1
        if g == pr:
            per_type[g]["correct"] += 1

    p("\nPer-type accuracy:")
    for et in unseen_list:
        if et in per_type:
            info = per_type[et]
            acc = info["correct"] / info["total"] * 100
            p(f"  {et:<35} {info['correct']:>3}/{info['total']:<3} = {acc:.1f}%")

    # Save results
    result = {
        "experiment": experiment_id,
        "description": exp["desc"],
        "input_lang": exp["input_lang"],
        "ontology_lang": onto_lang,
        "use_ontology": exp["use_ontology"],
        "unseen_types": unseen_list,
        "n_instances": total,
        "metrics": metrics,
        "per_type": per_type,
        "predictions": [
            {"gold": g, "pred": pr}
            for g, pr in zip(golds, preds)
        ],
    }

    out_path = os.path.join(out_dir, f"{experiment_id}_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    p(f"\nSaved -> {out_path}")

    return metrics


def print_comparison(all_results):
    """Print comparison table across all experiments."""
    p(f"\n{'='*72}")
    p("CROSS-LINGUAL COMPARISON TABLE")
    p(f"{'='*72}")
    p(f"{'Experiment':<12} {'Description':<45} {'micro_f1':>8} {'macro_f1':>8}")
    p("-" * 72)

    # Include EN-base if available
    en_results_path = os.path.join(config.RESULTS_DIR, "zeroshot_llm", "zeroshot_results.json")
    if os.path.exists(en_results_path):
        with open(en_results_path, encoding="utf-8") as f:
            en = json.load(f)
        p(f"{'EN-base':<12} {'English input + English ontology':<45} "
          f"{en['llm']['micro_f1']*100:>7.2f}% {en['llm']['macro_f1']*100:>7.2f}%")

    for exp_id, metrics in all_results.items():
        p(f"{exp_id.upper():<12} {'Cross-lingual experiment':<45} "
          f"{metrics['micro_f1']*100:>7.2f}% {metrics['macro_f1']*100:>7.2f}%")
    p(f"{'='*72}")


def main():
    parser = argparse.ArgumentParser(description="Cross-lingual event detection experiments")
    parser.add_argument("--experiment", type=str, default="all",
                        choices=["vi-a", "vi-b", "vi-c", "all"],
                        help="Which experiment to run (default: all)")
    args = parser.parse_args()

    if args.experiment == "all":
        exp_ids = ["vi-a", "vi-b", "vi-c"]
    else:
        exp_ids = [args.experiment]

    all_results = {}
    for exp_id in exp_ids:
        metrics = run_experiment(exp_id)
        if metrics:
            all_results[exp_id] = metrics

    if len(all_results) > 1:
        print_comparison(all_results)


if __name__ == "__main__":
    main()
