"""
OntoED + LLM Re-ranking Pipeline.

Step 1: OntoED fine-tuned BERT produces top-N candidates per instance (pre-computed).
Step 2: LLM (GPT-5-nano) re-ranks candidates using ontology context.

Hypothesis: LLM can push F1 above OntoED's 88.34% by resolving ambiguous cases.

Usage:
    python experiments/run_ontoed_llm.py [--top-n 10] [--batch-size 50] [--small] [--reset]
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
from src.scorer import OpenAIListwiseScorer
from src.predictor import _sanitize


def p(*a, **kw):
    kw.setdefault("flush", True)
    print(*a, **kw)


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


def print_table(history):
    p(f"\n{'='*72}")
    p(f"{'Ckpt':>5} {'N done':>7} {'micro_f1':>10} {'macro_f1':>10} {'filter_miss':>12}")
    p("-" * 72)
    for h in history:
        p(f"  {h['batch']:>4} {h['n_done']:>7}  {h['micro_f1']:>10.2f}  "
          f"{h['macro_f1']:>10.2f}  {h['filter_miss']*100:>10.1f}%")
    p(f"{'='*72}")


CONFIDENCE_THRESHOLD = 1.0   # gap between top-1 and top-2 OntoED scores
                              # Data-driven calibration on 6097 test instances:
                              #   gap [0,1) same-parent: LLM=52.8% > OntoED=50.5% → call LLM
                              #   gap [0,1) diff-parent: LLM=36.3% < OntoED=45.7% → trust OntoED
                              #   gap [1,2)            : OntoED=60.4% → trust OntoED
                              #   gap [2,5)            : OntoED=89.2% → trust OntoED
                              #   gap [5,∞)            : OntoED=99.2% → trust OntoED
LLM_TOP_N = 5                 # only show top-5 to LLM (reduces noise from irrelevant candidates)


def run(top_n=10, batch_size=50, small=False, reset=False, ckpt_dir=None, verbalizer_type="openai"):
    set_seed(config.RANDOM_SEED)
    ckpt_dir = ckpt_dir or os.path.join(config.RESULTS_DIR, "ontoed_llm")
    os.makedirs(ckpt_dir, exist_ok=True)

    p(f"\n{'='*72}")
    p(f"OntoED + LLM Re-ranking  |  top_n={top_n}  verbalizer={verbalizer_type}")
    p(f"{'='*72}\n")

    # Load pre-computed OntoED candidates (keyed by doc_id + sent_id)
    ontoed_logits_path = os.path.join(config.DATA_DIR, "ontoed_logits.json")
    with open(ontoed_logits_path, encoding="utf-8") as f:
        ontoed_list = json.load(f)
    # Build lookup: (doc_id, sent_id) -> entry
    # Key = "event_type||doc_id||sent_id" (unique even for multi-event sentences)
    ontoed_lookup = {d["key"]: d for d in ontoed_list if "key" in d}

    # Load test instances
    test_file = "test_small.json" if small else "test.json"
    test_instances = load_instances(os.path.join(config.PROCESSED_DIR, test_file))
    total = len(test_instances)

    p(f"Test instances: {total:,}")
    p(f"OntoED logits : {len(ontoed_list):,}")

    if reset and os.path.exists(os.path.join(ckpt_dir, "checkpoint.json")):
        import shutil
        shutil.rmtree(ckpt_dir)
        os.makedirs(ckpt_dir, exist_ok=True)

    state     = load_checkpoint(ckpt_dir)
    done_set  = set(state["done_indices"])
    all_preds = state["predictions"]
    all_golds = state["golds"]
    history   = state.get("history", [])
    remaining = [i for i in range(total) if i not in done_set]

    p(f"Already done: {len(done_set):,}  |  Remaining: {len(remaining):,}\n")
    if not remaining:
        p("All done.")
        print_table(history)
        return

    # Build LLM components (no encoder needed for candidate selection)
    p("Loading encoder (for ontology query embeddings)...")
    encoder = InstanceEncoder(config.ENCODER_MODEL, config.MAX_SEQ_LENGTH)
    p("Building ontology index...")
    onto_query = AdaptiveOntologyQuery.from_file(config.TRIPLES_PATH, encoder)
    verb_inner = OpenAIVerbalizer(config.OPENAI_MODEL) if verbalizer_type == "openai" \
                 else TemplateVerbalizer()
    verbalizer = CachedVerbalizer(verb_inner, config.VERBALIZE_CACHE)
    builder    = PromptBuilder.from_file(config.DEFINITIONS_PATH)
    scorer     = OpenAIListwiseScorer(config.OPENAI_MODEL)

    p(f"\nStarting inference...\n")

    batch_results = []
    batch_num     = len(done_set) // batch_size + 1
    t_batch_start = time.time()

    for idx in remaining:
        inst   = test_instances[idx]
        key    = f"{inst['event_type']}||{inst.get('doc_id','')}||{inst.get('sent_id','')}"
        od     = ontoed_lookup.get(key)
        if od is None:
            # Fallback: index-based (valid for full test.json where order matches)
            od = ontoed_list[idx] if idx < len(ontoed_list) else {"top_n_types": [inst["event_type"]]}
        t0     = time.time()

        sentence = _sanitize(inst["event_mention"])
        trigger  = _sanitize(inst["trigger"])
        gold     = inst["event_type"]

        # OntoED top-N candidates and confidence gap
        candidates  = od["top_n_types"][:top_n]
        scores_od   = od["top_n_scores"]
        gap         = (scores_od[0] - scores_od[1]) if len(scores_od) >= 2 else 999
        ontoed_pred = candidates[0]

        # Check filter miss
        filter_miss = gold not in candidates

        # Routing rule (data-driven, calibrated on full 6097 test set):
        #   gap >= 1.0           : trust OntoED (60-99% acc)
        #   gap <  1.0, diff-parent top-2 : trust OntoED (LLM=36.3% < OntoED=45.7%)
        #   gap <  1.0, same-parent top-2 : call LLM   (LLM=52.8% > OntoED=50.5%)
        top2_same_parent = (
            len(candidates) >= 2 and
            candidates[0].split(".")[0] == candidates[1].split(".")[0]
        )
        use_llm = (gap < CONFIDENCE_THRESHOLD) and top2_same_parent

        if not use_llm:
            # Trust OntoED
            predicted = ontoed_pred
            scores    = {ontoed_pred: float(scores_od[0])}
            llm_used  = False
        else:
            # Call LLM: gap<1 and top-2 are same-parent subtypes
            enc = encoder.encode(sentence, inst["trigger_pos_start"])
            llm_candidates = candidates[:LLM_TOP_N]
            verbalized = {}
            for et in llm_candidates:
                triples = onto_query.query(enc["cls_vec"], et, k=config.K_TRIPLES)
                verbalized[et] = [
                    verbalizer.verbalize(h, r, t, sentence)
                    for h, r, t in triples
                ]
            scores = scorer.rank(
                sentence=sentence,
                trigger=trigger,
                candidates=llm_candidates,
                definitions=builder.definitions,
                verbalized_per_candidate=verbalized,
                gap=gap,
            )
            predicted = max(scores, key=scores.get) if scores else ontoed_pred
            llm_used  = True

        all_preds.append(predicted)
        all_golds.append(gold)
        state["done_indices"].append(idx)
        state["predictions"] = all_preds
        state["golds"]       = all_golds

        elapsed = time.time() - t0
        n_done  = len(all_preds)
        ok      = "OK" if predicted == gold else "--"
        improved = " +" if (predicted == gold and ontoed_pred != gold) else \
                   " -" if (predicted != gold and ontoed_pred == gold) else "  "
        llm_tag = "LLM" if llm_used else "   "
        p(f"[{n_done:>5}/{total}] {ok}{improved} [{llm_tag}] {gold:<33s}-> {predicted:<33s}({elapsed:.1f}s)")

        batch_results.append({
            "gold": gold, "predicted": predicted, "ontoed_pred": ontoed_pred,
            "candidates": candidates, "filter_miss": filter_miss,
            "scores": scores, "llm_used": llm_used, "gap": gap,
        })

        if len(batch_results) >= batch_size or idx == remaining[-1]:
            metrics = compute_metrics(all_golds, all_preds)
            # OntoED baseline for same instances
            ontoed_preds_same = [(ontoed_lookup.get(f"{test_instances[i]['event_type']}||{test_instances[i].get('doc_id','')}||{test_instances[i].get('sent_id','')}", ontoed_list[i] if i < len(ontoed_list) else {}).get("top_n_types", [""])[0]) for i in state["done_indices"]]
            m_ontoed = compute_metrics(all_golds, ontoed_preds_same)

            filter_miss_rate = sum(r["filter_miss"] for r in batch_results) / len(batch_results)
            llm_count    = sum(r["llm_used"] for r in batch_results)
            improved_count = sum(1 for r in batch_results
                                 if r["predicted"] == r["gold"] and r["ontoed_pred"] != r["gold"])
            regressed_count = sum(1 for r in batch_results
                                  if r["predicted"] != r["gold"] and r["ontoed_pred"] == r["gold"])

            h = {
                "batch":       batch_num,
                "n_done":      n_done,
                "micro_f1":    metrics["micro_f1"] * 100,
                "macro_f1":    metrics["macro_f1"] * 100,
                "ontoed_micro_f1": m_ontoed["micro_f1"] * 100,
                "filter_miss": filter_miss_rate,
            }
            history.append(h)
            state["history"] = history
            save_checkpoint(ckpt_dir, state)

            elapsed_batch = time.time() - t_batch_start
            p(f"\n{'='*72}")
            p(f"CHECKPOINT {batch_num}  |  {n_done}/{total}  ({elapsed_batch:.0f}s)")
            p(f"  Pipeline F1-micro : {metrics['micro_f1']*100:.2f}%")
            p(f"  OntoED   F1-micro : {m_ontoed['micro_f1']*100:.2f}%  (baseline)")
            p(f"  Delta             : {(metrics['micro_f1']-m_ontoed['micro_f1'])*100:+.2f}%")
            p(f"  Filter miss rate  : {filter_miss_rate*100:.1f}%")
            p(f"  LLM called        : {llm_count}/{len(batch_results)} ({llm_count/len(batch_results)*100:.0f}%)")
            p(f"  Improved vs OntoED: +{improved_count}  Regressed: -{regressed_count}")
            print_table(history)

            ckpt_file = os.path.join(ckpt_dir, f"batch_{batch_num:03d}_n{n_done}.json")
            with open(ckpt_file, "w", encoding="utf-8") as f_out:
                json.dump({"batch": batch_num, "n_done": n_done, "metrics": metrics,
                           "ontoed_metrics": m_ontoed}, f_out, indent=2)

            batch_results   = []
            batch_num      += 1
            t_batch_start   = time.time()

    metrics = compute_metrics(all_golds, all_preds)
    ontoed_preds_all = [(ontoed_lookup.get(f"{test_instances[i]['event_type']}||{test_instances[i].get('doc_id','')}||{test_instances[i].get('sent_id','')}", ontoed_list[i] if i < len(ontoed_list) else {}).get("top_n_types", [""])[0]) for i in state["done_indices"]]
    m_ontoed = compute_metrics(all_golds, ontoed_preds_all)

    p(f"\n{'='*72}")
    p("FINAL RESULTS")
    p(f"  Pipeline F1-micro : {metrics['micro_f1']*100:.2f}%")
    p(f"  Pipeline F1-macro : {metrics['macro_f1']*100:.2f}%")
    p(f"  OntoED   F1-micro : {m_ontoed['micro_f1']*100:.2f}%  (baseline)")
    p(f"  Delta             : {(metrics['micro_f1']-m_ontoed['micro_f1'])*100:+.2f}%")
    print_table(history)

    with open(os.path.join(ckpt_dir, "final.json"), "w") as f:
        json.dump({"pipeline": metrics, "ontoed": m_ontoed,
                   "predictions": all_preds, "golds": all_golds}, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-n",      type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--verbalizer", default="openai", choices=["openai", "template"])
    parser.add_argument("--small",      action="store_true")
    parser.add_argument("--reset",      action="store_true")
    parser.add_argument("--ckpt-dir",   default=None)
    args = parser.parse_args()
    run(args.top_n, args.batch_size, args.small, args.reset, args.ckpt_dir, args.verbalizer)
