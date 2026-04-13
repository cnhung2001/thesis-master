"""
Ablation study — run all variants and produce a comparison table.

Variants:
  full_llm         — full pipeline, LLM verbalizer          (Ours-LLM)
  full_template    — full pipeline, template verbalizer      (Ours-Template)
  no_adaptive      — random triple selection instead of adaptive (w/o Adaptive Query)
  no_ontology      — skip triples entirely                   (w/o Ontology)
  k1               — k=1 triple
  k5               — k=5 triples

Usage:
    python experiments/run_ablation.py [--variants all|full_llm,full_template,...]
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
from src.verbalizer import TemplateVerbalizer, LLMVerbalizer, GeminiVerbalizer, OpenAIVerbalizer, CachedVerbalizer
from src.prompt_builder import PromptBuilder
from src.scorer import CandidateFilter, LLMScorer, GeminiScorer, OpenAIScorer
from src.predictor import OntologyPromptPredictor

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Variant: non-adaptive (random) ontology query
# ---------------------------------------------------------------------------

class RandomOntologyQuery:
    """Returns k random triples involving the event type (no similarity ranking)."""

    def __init__(self, triples: list, seed: int = 42):
        self.triples = triples
        self.rng = random.Random(seed)

    def query(self, sentence_vec, event_type: str, k: int = 3) -> list:
        candidates = [
            t for t in self.triples
            if t[0] == event_type or t[2] == event_type
        ]
        if not candidates:
            return []
        k = min(k, len(candidates))
        return self.rng.sample(candidates, k)


# ---------------------------------------------------------------------------
# Variant: no ontology (empty triple list)
# ---------------------------------------------------------------------------

class NoOntologyQuery:
    def query(self, sentence_vec, event_type: str, k: int = 3) -> list:
        return []


# ---------------------------------------------------------------------------
# Run a single variant
# ---------------------------------------------------------------------------

def run_variant(
    variant_name: str,
    test_instances: list,
    encoder: InstanceEncoder,
    filt: CandidateFilter,
    triples: list,
    verbalizer,
    builder: PromptBuilder,
    scorer: LLMScorer,
    k: int = 3,
    top_n: int = 10,
) -> dict:
    print(f"\n--- Variant: {variant_name} ---")

    # Choose ontology query strategy
    if "no_ontology" in variant_name:
        onto_query = NoOntologyQuery()
    elif "no_adaptive" in variant_name:
        onto_query = RandomOntologyQuery(triples)
    else:
        onto_query = AdaptiveOntologyQuery(triples, encoder)

    # Choose k
    if variant_name.endswith("k1"):
        k = 1
    elif variant_name.endswith("k5"):
        k = 5

    predictor = OntologyPromptPredictor(
        encoder=encoder, candidate_filter=filt, onto_query=onto_query,
        verbalizer=verbalizer, prompt_builder=builder, scorer=scorer,
        k_triples=k, top_n_candidates=top_n,
    )

    y_true, y_pred = [], []
    for inst in test_instances:
        result = predictor.predict(
            inst["event_mention"], inst["trigger"], inst["trigger_pos_start"]
        )
        y_true.append(inst["event_type"])
        y_pred.append(result["predicted"])

    metrics = compute_metrics(y_true, y_pred)
    print(f"  micro_f1={metrics['micro_f1']*100:.2f}  "
          f"macro_f1={metrics['macro_f1']*100:.2f}")
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

VARIANT_ORDER = [
    "full_llm", "full_template", "no_adaptive", "no_ontology", "k1", "k5"
]


def run(variants: list = None, k: int = 3, top_n: int = 10):
    set_seed(config.RANDOM_SEED)
    if variants is None:
        variants = VARIANT_ORDER

    print(f"\nAblation Study — variants: {variants}")

    test_instances = load_instances(os.path.join(config.PROCESSED_DIR, "test.json"))
    print(f"Test instances: {len(test_instances):,}")

    with open(config.TRIPLES_PATH, encoding="utf-8") as f:
        triples = json.load(f)

    encoder = InstanceEncoder(config.ENCODER_MODEL, config.MAX_SEQ_LENGTH)
    filt    = CandidateFilter()
    filt.load(config.PROTOTYPES_PATH)
    builder = PromptBuilder.from_file(config.DEFINITIONS_PATH)

    # Build shared verbalizer/scorer (OpenAI — no GPU needed)
    llm_cached  = CachedVerbalizer(OpenAIVerbalizer(config.OPENAI_MODEL), config.VERBALIZE_CACHE)
    scorer_llm  = OpenAIScorer(config.OPENAI_MODEL)

    tmpl_cached = CachedVerbalizer(TemplateVerbalizer(), config.VERBALIZE_CACHE)
    scorer_tmpl = OpenAIScorer(config.OPENAI_MODEL)

    results = {}
    for v in variants:
        use_llm = "llm" in v or v in ("no_adaptive", "no_ontology", "k1", "k5")
        verbalizer = llm_cached if use_llm else tmpl_cached
        scorer     = scorer_llm  if use_llm else scorer_tmpl

        results[v] = run_variant(
            v, test_instances, encoder, filt, triples,
            verbalizer, builder, scorer, k, top_n
        )

    # Print comparison table
    print(f"\n{'='*60}")
    print(f"{'Variant':<20} {'micro_f1':>10} {'macro_f1':>10}")
    print("-" * 42)
    for v, m in results.items():
        print(f"{v:<20} {m['micro_f1']*100:>10.2f} {m['macro_f1']*100:>10.2f}")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(config.RESULTS_DIR, "ablation.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variants", default="all",
        help="Comma-separated variant names, or 'all'"
    )
    parser.add_argument("--k",     type=int, default=config.K_TRIPLES)
    parser.add_argument("--top-n", type=int, default=config.TOP_N_CANDIDATES)
    args = parser.parse_args()

    vlist = None if args.variants == "all" else args.variants.split(",")
    run(vlist, args.k, args.top_n)
