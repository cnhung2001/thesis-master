"""
Pure LLM + Ontology pipeline — matches thesis proposal architecture.

ALL instances are classified by the LLM (no OntoED backbone, no confidence routing).
Pipeline: Encode → Filter candidates → Query ontology → Verbalize → LLM scores → Predict

Three modes:
  full:          Ontology definitions + triples (proposed method)
  no-ontology:   Definitions only, no triples (ablation)
  no-definition: No definitions, no triples (pure LLM baseline)

Usage:
    python experiments/run_pure_llm.py --mode full
    python experiments/run_pure_llm.py --mode no-ontology
    python experiments/run_pure_llm.py --mode no-definition
    python experiments/run_pure_llm.py --mode all
    python experiments/run_pure_llm.py --mode all --test-file test_small.json
"""
import argparse
import io
import json
import os
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.utils import load_instances, compute_metrics, set_seed
from src.encoder import InstanceEncoder
from src.ontology_query import AdaptiveOntologyQuery
from src.verbalizer import TemplateVerbalizer, OpenAIVerbalizer, CachedVerbalizer
from src.prompt_builder import PromptBuilder
from src.scorer import CandidateFilter, OpenAIListwiseScorer


def p(*a, **kw):
    kw.setdefault("flush", True)
    print(*a, **kw)


def _sanitize(text: str) -> str:
    return text.replace('"', "'").replace('\n', ' ').replace('\r', ' ').replace('\\', ' ')


def run_mode(mode: str, test_file: str, verbalizer_type: str = "template"):
    """Run one mode of the pure LLM pipeline."""
    out_dir = os.path.join(config.RESULTS_DIR, "pure_llm")
    os.makedirs(out_dir, exist_ok=True)

    mode_desc = {
        "full":          "Ontology definitions + triples (proposed method)",
        "no-ontology":   "Definitions only, no triples (ablation)",
        "no-definition": "No definitions, no triples (pure LLM baseline)",
    }

    p(f"\n{'='*72}")
    p(f"Pure LLM Pipeline — Mode: {mode}")
    p(f"  {mode_desc[mode]}")
    p(f"  Verbalizer: {verbalizer_type}")
    p(f"{'='*72}\n")

    set_seed(config.RANDOM_SEED)

    # Load test data
    test_path = os.path.join(config.PROCESSED_DIR, test_file)
    test_instances = load_instances(test_path)
    total = len(test_instances)
    p(f"Test instances: {total}")

    # Load components
    p("Loading encoder and prototypes...")
    encoder = InstanceEncoder(config.ENCODER_MODEL, config.MAX_SEQ_LENGTH)

    # Build candidate filter from pre-computed prototypes
    import torch
    proto_data = torch.load(config.PROTOTYPES_PATH, map_location="cpu")
    candidate_filter = CandidateFilter()
    candidate_filter.prototypes = proto_data  # dict {event_type: tensor}

    # Ontology query (only for "full" mode)
    onto_query = None
    verbalizer = None
    if mode == "full":
        p("Loading ontology query index...")
        onto_query = AdaptiveOntologyQuery.from_file(config.TRIPLES_PATH, encoder)
        if verbalizer_type == "openai":
            inner = OpenAIVerbalizer(config.OPENAI_MODEL)
            verbalizer = CachedVerbalizer(inner, config.VERBALIZE_CACHE)
        else:
            verbalizer = TemplateVerbalizer()

    # Definitions
    if mode in ("full", "no-ontology"):
        builder = PromptBuilder.from_file(config.DEFINITIONS_PATH)
    else:
        # No definitions — use generic placeholders
        builder = PromptBuilder({})

    # Scorer
    scorer = OpenAIListwiseScorer(config.OPENAI_MODEL)

    preds = []
    golds = []
    t_start = time.time()

    BATCH_SIZE = 50
    p(f"\nRunning inference on {total} instances...\n")

    for i, inst in enumerate(test_instances):
        sentence = _sanitize(inst["event_mention"])
        trigger  = _sanitize(inst["trigger"])
        gold     = inst["event_type"]
        trigger_pos = inst["trigger_pos_start"]

        # Step 1: Encode
        enc = encoder.encode(sentence, trigger_pos)

        # Step 2: Filter candidates
        candidates = candidate_filter.filter(enc["trigger_vec"], top_n=config.TOP_N_CANDIDATES)

        # Step 3: Query ontology + verbalize (only for "full" mode)
        verbalized = {}
        for et in candidates:
            if mode == "full" and onto_query is not None:
                triples = onto_query.query(enc["cls_vec"], et, k=config.K_TRIPLES)
                verbalized[et] = [
                    verbalizer.verbalize(h, r, t, sentence)
                    for h, r, t in triples
                ]
            else:
                verbalized[et] = []

        # Step 4: LLM scores all candidates
        scores = scorer.rank(
            sentence=sentence,
            trigger=trigger,
            candidates=candidates,
            definitions=builder.definitions,
            verbalized_per_candidate=verbalized,
        )
        pred = max(scores, key=scores.get) if scores else candidates[0]

        preds.append(pred)
        golds.append(gold)

        ok = "OK" if pred == gold else "--"
        if (i + 1) % 20 == 0 or (i + 1) == total:
            elapsed = time.time() - t_start
            speed = elapsed / (i + 1)
            eta = speed * (total - i - 1)
            acc_so_far = sum(1 for g, pr in zip(golds, preds) if g == pr) / len(golds)
            p(f"[{i+1:>4}/{total}] {ok}  acc={acc_so_far*100:.1f}%  "
              f"({speed:.1f}s/inst, ETA {eta/60:.0f}min)")

        # Checkpoint
        if (i + 1) % BATCH_SIZE == 0:
            m_tmp = compute_metrics(golds, preds)
            p(f"  >> Checkpoint: micro_f1={m_tmp['micro_f1']*100:.2f}%  "
              f"macro_f1={m_tmp['macro_f1']*100:.2f}%")

    # Final metrics
    metrics = compute_metrics(golds, preds)
    elapsed = time.time() - t_start

    p(f"\n{'='*72}")
    p(f"RESULTS — Pure LLM Pipeline ({mode})")
    p(f"  micro_f1 = {metrics['micro_f1']*100:.2f}%")
    p(f"  macro_f1 = {metrics['macro_f1']*100:.2f}%")
    p(f"  macro_p  = {metrics['macro_precision']*100:.2f}%")
    p(f"  macro_r  = {metrics['macro_recall']*100:.2f}%")
    p(f"  Total: {total} instances, {sum(1 for g, pr in zip(golds, preds) if g == pr)} correct")
    p(f"  Time:  {elapsed:.0f}s ({elapsed/total:.1f}s/instance)")
    p(f"{'='*72}")

    # Save
    result = {
        "mode": mode,
        "verbalizer": verbalizer_type,
        "test_file": test_file,
        "n_instances": total,
        "metrics": metrics,
        "elapsed_sec": elapsed,
        "predictions": [
            {"gold": g, "pred": pr}
            for g, pr in zip(golds, preds)
        ],
    }
    out_path = os.path.join(out_dir, f"pure_llm_{mode}_{verbalizer_type}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    p(f"Saved -> {out_path}")

    return metrics


def print_comparison(all_results):
    """Print comparison table across all modes."""
    p(f"\n{'='*72}")
    p("PURE LLM PIPELINE — ABLATION COMPARISON")
    p(f"{'='*72}")
    p(f"{'Mode':<20} {'Description':<35} {'micro_f1':>8} {'macro_f1':>8}")
    p("-" * 72)
    descs = {
        "full":          "Ontology defs + triples",
        "no-ontology":   "Definitions only",
        "no-definition": "Pure LLM (no knowledge)",
    }
    for mode, metrics in all_results.items():
        p(f"{mode:<20} {descs.get(mode, ''):<35} "
          f"{metrics['micro_f1']*100:>7.2f}% {metrics['macro_f1']*100:>7.2f}%")
    p(f"{'='*72}")


def main():
    parser = argparse.ArgumentParser(description="Pure LLM + Ontology pipeline")
    parser.add_argument("--mode", type=str, default="all",
                        choices=["full", "no-ontology", "no-definition", "all"])
    parser.add_argument("--test-file", type=str, default="test_small.json",
                        help="Test file name in data/processed/ (default: test_small.json)")
    parser.add_argument("--verbalizer", type=str, default="template",
                        choices=["template", "openai"],
                        help="Verbalizer type for 'full' mode (default: template)")
    args = parser.parse_args()

    if args.mode == "all":
        modes = ["full", "no-ontology", "no-definition"]
    else:
        modes = [args.mode]

    all_results = {}
    for mode in modes:
        metrics = run_mode(mode, args.test_file, args.verbalizer)
        if metrics:
            all_results[mode] = metrics

    if len(all_results) > 1:
        print_comparison(all_results)


if __name__ == "__main__":
    main()
