"""
Few-shot evaluation: build prototypes from X% of training data, test on test set.

Ratios: 1%, 5%, 10%, 15%, 20%  (config.FEWSHOT_RATIOS)
Seeds:  5 per ratio             (config.FEWSHOT_SEEDS)

Usage:
    python experiments/run_fewshot.py [--verbalizer template|openai]
                                      [--small]   # use test_small.json (295 inst, fast)
                                      [--seeds 1] # how many seeds (default all 5)
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.utils import load_instances, set_seed, compute_metrics, sample_fewshot
from src.encoder import InstanceEncoder
from src.ontology_query import AdaptiveOntologyQuery
from src.verbalizer import TemplateVerbalizer, OpenAIVerbalizer, CachedVerbalizer
from src.prompt_builder import PromptBuilder
from src.scorer import CandidateFilter, OpenAIListwiseScorer
from src.predictor import OntologyPromptPredictor


def p(*a, **kw):
    kw.setdefault("flush", True)
    print(*a, **kw)


def run_single(ratio, seed, train_instances, test_instances,
               encoder, onto_query, verbalizer, builder):
    """One (ratio, seed) run. Returns metrics."""
    sampled = sample_fewshot(train_instances, ratio, seed)
    p(f"    ratio={ratio:.0%}  seed={seed}  train_n={len(sampled):,}", end="  ")

    filt = CandidateFilter()
    filt.build_prototypes(sampled, encoder)

    scorer    = OpenAIListwiseScorer(config.OPENAI_MODEL)
    predictor = OntologyPromptPredictor(
        encoder=encoder, candidate_filter=filt, onto_query=onto_query,
        verbalizer=verbalizer, prompt_builder=builder, scorer=scorer,
        k_triples=config.K_TRIPLES, top_n_candidates=config.TOP_N_CANDIDATES,
    )

    preds, golds = [], []
    t0 = time.time()
    for inst in test_instances:
        res = predictor.predict(inst["event_mention"], inst["trigger"],
                                inst["trigger_pos_start"])
        preds.append(res["predicted"])
        golds.append(inst["event_type"])

    m = compute_metrics(golds, preds)
    p(f"micro_f1={m['micro_f1']*100:.2f}%  macro_f1={m['macro_f1']*100:.2f}%"
      f"  ({(time.time()-t0)/60:.1f}min)")
    return m


def run(verbalizer_type="template", small=False, n_seeds=None, out_dir=None):
    out_dir = out_dir or os.path.join(config.RESULTS_DIR, "fewshot")
    os.makedirs(out_dir, exist_ok=True)

    test_file      = "test_small.json" if small else "test.json"
    train_instances = load_instances(os.path.join(config.PROCESSED_DIR, "train.json"))
    test_instances  = load_instances(os.path.join(config.PROCESSED_DIR, test_file))
    seeds  = config.FEWSHOT_SEEDS[:n_seeds] if n_seeds else config.FEWSHOT_SEEDS
    ratios = config.FEWSHOT_RATIOS

    p(f"\n{'='*72}")
    p(f"Few-shot  |  verbalizer={verbalizer_type}  test={test_file}  seeds={seeds}")
    p(f"Ratios: {[f'{r:.0%}' for r in ratios]}   "
      f"Train: {len(train_instances):,}  Test: {len(test_instances):,}")
    p(f"{'='*72}\n")

    p("Loading shared components ...")
    encoder    = InstanceEncoder(config.ENCODER_MODEL, config.MAX_SEQ_LENGTH)
    onto_query = AdaptiveOntologyQuery.from_file(config.TRIPLES_PATH, encoder)
    verb_inner = OpenAIVerbalizer(config.OPENAI_MODEL) if verbalizer_type == "openai" \
                 else TemplateVerbalizer()
    verbalizer = CachedVerbalizer(verb_inner, config.VERBALIZE_CACHE)
    builder    = PromptBuilder.from_file(config.DEFINITIONS_PATH)

    all_results = {}

    for ratio in ratios:
        key = f"{ratio:.0%}"
        all_results[key] = []
        p(f"\n--- Ratio {key} ---")
        for seed in seeds:
            m = run_single(ratio, seed, train_instances, test_instances,
                           encoder, onto_query, verbalizer, builder)
            all_results[key].append({
                "seed": seed,
                "micro_f1": m["micro_f1"],
                "macro_f1": m["macro_f1"],
            })

    # Summary table
    p(f"\n{'='*72}")
    p(f"{'Ratio':>6}  {'micro mean':>11}  {'micro std':>10}  {'macro mean':>11}")
    p("-" * 48)
    summary = {}
    for key, runs in all_results.items():
        micro = [r["micro_f1"] * 100 for r in runs]
        macro = [r["macro_f1"] * 100 for r in runs]
        mu_mi = statistics.mean(micro)
        sd_mi = statistics.stdev(micro) if len(micro) > 1 else 0.0
        mu_ma = statistics.mean(macro)
        p(f"  {key:>5}   {mu_mi:>9.2f}%  {sd_mi:>8.2f}%  {mu_ma:>9.2f}%")
        summary[key] = {"micro_mean": mu_mi, "micro_std": sd_mi,
                        "macro_mean": mu_ma, "runs": runs}
    p(f"{'='*72}")

    out = os.path.join(out_dir, f"fewshot_{verbalizer_type}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    p(f"Saved -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbalizer", default="template",
                        choices=["template", "openai"])
    parser.add_argument("--small",  action="store_true",
                        help="Use test_small.json (295 inst) for quick results")
    parser.add_argument("--seeds",  type=int, default=None,
                        help="Number of seeds (default: all 5)")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    run(args.verbalizer, args.small, args.seeds, args.out_dir)
