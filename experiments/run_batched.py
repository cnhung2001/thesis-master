"""
Batched evaluation with checkpointing, per-checkpoint metrics, and self-improvement.

Features:
  - Resume from last checkpoint automatically
  - Evaluate + save metrics at every batch
  - Diagnose bottlenecks after each checkpoint
  - Print running comparison table across checkpoints

Usage:
    python experiments/run_batched.py [--batch-size 200] [--verbalizer openai]
                                      [--checkpoint-dir results/batched]
                                      [--reset]
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.utils import load_instances, set_seed, compute_metrics
from src.encoder import InstanceEncoder
from src.ontology_query import AdaptiveOntologyQuery
from src.verbalizer import TemplateVerbalizer, OpenAIVerbalizer, CachedVerbalizer
from src.prompt_builder import PromptBuilder
from src.scorer import CandidateFilter, OpenAIListwiseScorer
from src.ontoed_filter import OntoEDFilter
from src.predictor import OntologyPromptPredictor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def p(*args, **kwargs):
    """print with flush=True."""
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


def load_checkpoint(ckpt_dir):
    path = os.path.join(ckpt_dir, "checkpoint.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {"done_indices": [], "predictions": [], "golds": [], "history": []}


def save_checkpoint(ckpt_dir, state):
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(os.path.join(ckpt_dir, "checkpoint.json"), "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def diagnose(batch_results, top_n):
    filter_misses, ties, gold_ranks = 0, 0, []
    errors = defaultdict(int)

    for r in batch_results:
        gold, candidates = r["gold"], r["candidates"]
        scores, predicted = r["scores"], r["predicted"]

        if gold not in candidates:
            filter_misses += 1
        else:
            gold_ranks.append(candidates.index(gold))

        sorted_scores = sorted(scores.values(), reverse=True)
        if len(sorted_scores) >= 2 and sorted_scores[0] == sorted_scores[1]:
            ties += 1

        if predicted != gold:
            errors[(gold, predicted)] += 1

    n = len(batch_results)
    top_errors = sorted(errors.items(), key=lambda x: -x[1])[:5]
    return {
        "n": n,
        "filter_miss_rate": filter_misses / n if n else 0,
        "scorer_tie_rate":  ties / n if n else 0,
        "avg_gold_rank":    sum(gold_ranks) / len(gold_ranks) if gold_ranks else -1,
        "top_errors": [{"gold": g, "pred": pr, "count": c} for (g, pr), c in top_errors],
    }


def print_diagnosis(diag, batch_num):
    p(f"\n  --- Batch {batch_num} Diagnosis ---")
    p(f"  Filter miss rate : {diag['filter_miss_rate']*100:.1f}%  (gold not in top-10)")
    p(f"  Scorer tie rate  : {diag['scorer_tie_rate']*100:.1f}%  (top candidates tie)")
    p(f"  Avg gold rank    : {diag['avg_gold_rank']:.1f}  (rank when gold IS in candidates)")
    if diag["top_errors"]:
        p("  Top error pairs:")
        for e in diag["top_errors"]:
            p(f"    {e['gold']:<35s} -> {e['pred']:<35s}  x{e['count']}")


def improvement_suggestion(diag):
    if diag["filter_miss_rate"] > 0.30:
        return "BOTTLENECK: Candidate filter miss >30% -- consider increasing top_n_candidates"
    if diag["scorer_tie_rate"] > 0.40:
        return "BOTTLENECK: Scorer ties >40% -- listwise prompt needs more differentiation"
    if diag["avg_gold_rank"] > 3:
        return "BOTTLENECK: Gold ranked low in candidates -- prototype quality needs improvement"
    return "Pipeline balanced -- no dominant bottleneck detected"


def print_checkpoint_table(history):
    p(f"\n{'='*72}")
    p(f"{'Ckpt':>6} {'N done':>8} {'micro_f1':>10} {'macro_f1':>10} "
      f"{'Filter miss':>13} {'Tie rate':>10}")
    p("-" * 72)
    for h in history:
        p(f"  {h['batch']:>4}  {h['n_done']:>8}  {h['micro_f1']:>10.2f}  "
          f"{h['macro_f1']:>10.2f}  {h['filter_miss']*100:>11.1f}%  "
          f"{h['tie_rate']*100:>9.1f}%")
    p(f"{'='*72}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(batch_size=200, verbalizer_type="openai",
        ckpt_dir=None, reset=False, top_n=10, hierarchical=False, small=False):

    set_seed(config.RANDOM_SEED)
    if ckpt_dir is None:
        ckpt_dir = os.path.join(config.RESULTS_DIR, f"batched_{verbalizer_type}")

    p(f"\n{'='*72}")
    p(f"Batched Evaluation  |  batch={batch_size}  verbalizer={verbalizer_type}  "
      f"top_n={top_n}  hierarchical={hierarchical}")
    p(f"Checkpoint dir: {ckpt_dir}")
    p(f"{'='*72}\n")

    test_file = "test_small.json" if small else "test.json"
    test_instances = load_instances(os.path.join(config.PROCESSED_DIR, test_file))
    total = len(test_instances)
    p(f"Total test instances: {total:,}")

    if reset and os.path.exists(ckpt_dir):
        existing = load_checkpoint(ckpt_dir)
        if existing.get("done_indices"):
            # Checkpoint has saved progress — resume instead of wiping
            p(f"Reset skipped: {len(existing['done_indices'])} instances saved, resuming from checkpoint.")
        else:
            import shutil
            shutil.rmtree(ckpt_dir)
            p("Reset: removed empty checkpoint, starting fresh.")

    state    = load_checkpoint(ckpt_dir)
    done_set = set(state["done_indices"])
    all_preds = state["predictions"]
    all_golds = state["golds"]
    history   = state.get("history", [])

    remaining = [i for i in range(total) if i not in done_set]
    p(f"Already done: {len(done_set):,}  |  Remaining: {len(remaining):,}\n")

    if not remaining:
        p("All instances already evaluated.")
        print_checkpoint_table(history)
        return

    # Build pipeline
    p("Loading encoder ...")
    encoder = InstanceEncoder(config.ENCODER_MODEL, config.MAX_SEQ_LENGTH)
    p("Loading OntoED candidate filter (logit-based) ...")
    ontoed_filt = OntoEDFilter(
        checkpoint_dir=config.ENCODER_MODEL,
        label_path=os.path.join(config.ONTOEVENT_DIR, "event_dict_test_data.json"),
        encoder=encoder,
    )
    filt = CandidateFilter()   # kept as fallback
    p("Building ontology index ...")
    onto_query = AdaptiveOntologyQuery.from_file(config.TRIPLES_PATH, encoder)

    verb_inner = OpenAIVerbalizer(config.OPENAI_MODEL) if verbalizer_type == "openai" \
                 else TemplateVerbalizer()
    verbalizer = CachedVerbalizer(verb_inner, config.VERBALIZE_CACHE)
    scorer     = OpenAIListwiseScorer(config.OPENAI_MODEL)
    builder    = PromptBuilder.from_file(config.DEFINITIONS_PATH)

    predictor = OntologyPromptPredictor(
        encoder=encoder, candidate_filter=filt, onto_query=onto_query,
        verbalizer=verbalizer, prompt_builder=builder, scorer=scorer,
        k_triples=config.K_TRIPLES, top_n_candidates=top_n,
        hierarchical=hierarchical, ontoed_filter=ontoed_filt,
    )

    p(f"\nStarting inference ...\n")

    batch_results   = []
    batch_num       = len(done_set) // batch_size + 1
    t_batch_start   = time.time()

    for idx in remaining:
        inst = test_instances[idx]
        t0   = time.time()

        tp = inst.get("trigger_pos")
        t_end = tp[1] if isinstance(tp, list) and len(tp) > 1 else inst["trigger_pos_start"] + 1
        result = predictor.predict(
            inst["event_mention"], inst["trigger"], inst["trigger_pos_start"],
            tokens=inst.get("event_mention_tokens"), trigger_end=t_end,
        )
        result["gold"] = inst["event_type"]

        all_preds.append(result["predicted"])
        all_golds.append(inst["event_type"])
        batch_results.append(result)
        state["done_indices"].append(idx)
        state["predictions"] = all_preds
        state["golds"]       = all_golds

        elapsed = time.time() - t0
        n_done  = len(all_preds)
        ok      = "OK" if result["predicted"] == inst["event_type"] else "--"
        p(f"[{n_done:>5}/{total}] {ok}  {inst['event_type']:<35s}"
          f"-> {result['predicted']:<35s}  ({elapsed:.1f}s)")

        if len(batch_results) >= batch_size or idx == remaining[-1]:
            batch_elapsed = time.time() - t_batch_start
            metrics   = compute_metrics(all_golds, all_preds)
            diag      = diagnose(batch_results, top_n)
            suggestion = improvement_suggestion(diag)

            h = {
                "batch":       batch_num,
                "n_done":      n_done,
                "micro_f1":    metrics["micro_f1"] * 100,
                "macro_f1":    metrics["macro_f1"] * 100,
                "filter_miss": diag["filter_miss_rate"],
                "tie_rate":    diag["scorer_tie_rate"],
                "elapsed_s":   batch_elapsed,
                "suggestion":  suggestion,
            }
            history.append(h)
            state["history"] = history
            save_checkpoint(ckpt_dir, state)

            ckpt_file = os.path.join(ckpt_dir, f"batch_{batch_num:03d}_n{n_done}.json")
            with open(ckpt_file, "w", encoding="utf-8") as f:
                json.dump({"batch": batch_num, "n_done": n_done,
                           "metrics": metrics, "diagnosis": diag,
                           "suggestion": suggestion}, f, ensure_ascii=False, indent=2)

            p(f"\n{'='*72}")
            p(f"CHECKPOINT {batch_num}  |  {n_done}/{total} done  ({batch_elapsed:.0f}s)")
            p(f"  micro_f1 : {metrics['micro_f1']*100:.2f}")
            p(f"  macro_f1 : {metrics['macro_f1']*100:.2f}")
            p(f"  macro_p  : {metrics['macro_precision']*100:.2f}")
            p(f"  macro_r  : {metrics['macro_recall']*100:.2f}")
            print_diagnosis(diag, batch_num)
            p(f"\n  >> {suggestion}")
            print_checkpoint_table(history)
            p(f"  Saved -> {ckpt_file}")

            batch_results = []
            batch_num    += 1
            t_batch_start = time.time()

    metrics = compute_metrics(all_golds, all_preds)
    p(f"\n{'='*72}")
    p("FINAL RESULTS")
    p(f"  micro_f1 : {metrics['micro_f1']*100:.2f}")
    p(f"  macro_f1 : {metrics['macro_f1']*100:.2f}")
    print_checkpoint_table(history)

    final_path = os.path.join(ckpt_dir, "final_results.json")
    with open(final_path, "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "history": history,
                   "predictions": all_preds, "golds": all_golds},
                  f, ensure_ascii=False, indent=2)
    p(f"\nFinal results saved -> {final_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size",     type=int, default=50)
    parser.add_argument("--verbalizer",     default="openai",
                        choices=["openai", "template"])
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--top-n",          type=int, default=config.TOP_N_CANDIDATES)
    parser.add_argument("--hierarchical",   action="store_true",
                        help="Two-stage: prototype selects parent, LLM ranks only that parent's subtypes")
    parser.add_argument("--small",          action="store_true",
                        help="Use data/processed/test_small.json instead of full test set")
    parser.add_argument("--reset",          action="store_true")
    args = parser.parse_args()
    run(args.batch_size, args.verbalizer, args.checkpoint_dir, args.reset,
        args.top_n, args.hierarchical, args.small)
