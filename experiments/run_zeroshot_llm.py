"""
Zero-shot evaluation: classify test instances from 10 UNSEEN event types
using only LLM + ontology definitions (no training examples, no prototypes).

Split (fixed seed=42): 80 seen / 10 val / 10 unseen-test types.
For each of 767 instances from unseen types:
  - Candidates = the 10 unseen types only
  - LLM re-ranks using ontology definitions + triples
  - No OntoED prototypes involved

Baseline comparisons:
  - Random: 10% (uniform over 10 types)
  - OntoED (cheating): computed from pre-computed logits (model saw all 100 types)

Usage:
    python experiments/run_zeroshot_llm.py
"""
import json
import os
import random
import sys
import codecs

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.utils import load_instances, compute_metrics
from src.encoder import InstanceEncoder
from src.ontology_query import AdaptiveOntologyQuery
from src.verbalizer import OpenAIVerbalizer, CachedVerbalizer
from src.prompt_builder import PromptBuilder
from src.scorer import OpenAIListwiseScorer
from src.predictor import _sanitize


def p(*a, **kw):
    kw.setdefault("flush", True)
    print(*a, **kw)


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


def load_ontoed_top1(unseen_types):
    """Load OntoED top-1 prediction for unseen-type instances (cheating baseline)."""
    path = os.path.join(config.DATA_DIR, "ontoed_logits.json")
    with open(path, encoding="utf-8") as f:
        logits = json.load(f)
    lookup = {d["key"]: d["top_n_types"][0] for d in logits if "key" in d}
    return lookup


def run():
    out_dir = os.path.join(config.RESULTS_DIR, "zeroshot_llm")
    os.makedirs(out_dir, exist_ok=True)

    p(f"\n{'='*72}")
    p("Zero-shot LLM  |  10 unseen event types  |  LLM + ontology only")
    p(f"{'='*72}\n")

    # Type split
    seen_types, val_types, unseen_types = get_zeroshot_split()
    unseen_list = sorted(unseen_types)
    p(f"Seen types   : {len(seen_types)}")
    p(f"Val types    : {len(val_types)}")
    p(f"Unseen types : {len(unseen_types)}")
    p(f"  {unseen_list}\n")

    # Load test instances — only unseen types
    all_test = load_instances(os.path.join(config.PROCESSED_DIR, "test.json"))
    test_instances = [inst for inst in all_test if inst["event_type"] in unseen_types]
    total = len(test_instances)
    p(f"Test instances (unseen types): {total:,}\n")

    # OntoED baseline (cheating)
    ontoed_lookup = load_ontoed_top1(unseen_types)

    # LLM components
    p("Loading LLM components...")
    encoder    = InstanceEncoder(config.ENCODER_MODEL, config.MAX_SEQ_LENGTH)
    onto_query = AdaptiveOntologyQuery.from_file(config.TRIPLES_PATH, encoder)
    verbalizer = CachedVerbalizer(OpenAIVerbalizer(config.OPENAI_MODEL), config.VERBALIZE_CACHE)
    builder    = PromptBuilder.from_file(config.DEFINITIONS_PATH)
    scorer     = OpenAIListwiseScorer(config.OPENAI_MODEL)

    preds_llm    = []
    preds_ontoed = []
    golds        = []

    p(f"Running zero-shot inference on {total} instances...\n")

    for i, inst in enumerate(test_instances):
        sentence = _sanitize(inst["event_mention"])
        trigger  = _sanitize(inst["trigger"])
        gold     = inst["event_type"]

        # LLM classifies among the 10 unseen types using ontology
        enc = encoder.encode(sentence, inst["trigger_pos_start"])
        verbalized = {}
        for et in unseen_list:
            triples = onto_query.query(enc["cls_vec"], et, k=config.K_TRIPLES)
            verbalized[et] = [verbalizer.verbalize(h, r, t, sentence) for h, r, t in triples]

        scores = scorer.rank(
            sentence=sentence,
            trigger=trigger,
            candidates=unseen_list,
            definitions=builder.definitions,
            verbalized_per_candidate=verbalized,
            gap=999,  # force standard ranking mode (all candidates, not just top-2)
        )
        pred_llm = max(scores, key=scores.get) if scores else unseen_list[0]

        # OntoED top-1 (cheating baseline — saw all 100 types during training)
        key = f"{gold}||{inst.get('doc_id','')}||{inst.get('sent_id','')}"
        pred_ontoed = ontoed_lookup.get(key, unseen_list[0])

        preds_llm.append(pred_llm)
        preds_ontoed.append(pred_ontoed)
        golds.append(gold)

        ok_llm    = "OK" if pred_llm    == gold else "--"
        ok_oed    = "OK" if pred_ontoed == gold else "--"
        p(f"[{i+1:>4}/{total}] LLM:{ok_llm} OED:{ok_oed}  {gold:<30} -> LLM:{pred_llm:<30} OED:{pred_ontoed}")

    # Metrics
    m_llm    = compute_metrics(golds, preds_llm)
    m_ontoed = compute_metrics(golds, preds_ontoed)
    random_baseline = 1.0 / len(unseen_list)

    p(f"\n{'='*72}")
    p("ZERO-SHOT RESULTS  (10 unseen types, no training examples)")
    p(f"  LLM (ours)          micro_f1 = {m_llm['micro_f1']*100:.2f}%  macro_f1 = {m_llm['macro_f1']*100:.2f}%")
    p(f"  OntoED (cheating)   micro_f1 = {m_ontoed['micro_f1']*100:.2f}%  macro_f1 = {m_ontoed['macro_f1']*100:.2f}%")
    p(f"  Random baseline               = {random_baseline*100:.1f}%")
    p(f"{'='*72}")

    out = {
        "unseen_types": unseen_list,
        "n_instances": total,
        "llm": {"micro_f1": m_llm["micro_f1"], "macro_f1": m_llm["macro_f1"]},
        "ontoed_cheating": {"micro_f1": m_ontoed["micro_f1"], "macro_f1": m_ontoed["macro_f1"]},
        "random_baseline": random_baseline,
        "predictions": [
            {"gold": g, "pred_llm": pl, "pred_ontoed": po}
            for g, pl, po in zip(golds, preds_llm, preds_ontoed)
        ],
    }
    with open(os.path.join(out_dir, "zeroshot_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    p(f"Saved -> {out_dir}/zeroshot_results.json")


if __name__ == "__main__":
    run()
