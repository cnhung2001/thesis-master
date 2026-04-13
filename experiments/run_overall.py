"""
Overall experiment: evaluate on the full test set.

Usage:
    python experiments/run_overall.py [--verbalizer template|llm]
                                      [--k 3] [--top-n 10]

Requires:
    data/processed/train.json, test.json
    data/ontology/triples.json, event_definitions.json
    data/prototypes.pt   (run scripts/compute_prototypes.py first)
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.utils import load_instances, set_seed, compute_metrics
from src.encoder import InstanceEncoder
from src.ontology_query import AdaptiveOntologyQuery
from src.verbalizer import TemplateVerbalizer, LLMVerbalizer, GeminiVerbalizer, OpenAIVerbalizer, CachedVerbalizer
from src.prompt_builder import PromptBuilder
from src.scorer import CandidateFilter, LLMScorer, GeminiScorer, OpenAIScorer
from src.predictor import OntologyPromptPredictor


def build_pipeline(verbalizer_type: str, k: int, top_n: int,
                   shared_llm=None):
    encoder = InstanceEncoder(config.ENCODER_MODEL, config.MAX_SEQ_LENGTH)

    # Candidate filter — load pre-computed prototypes
    filt = CandidateFilter()
    filt.load(config.PROTOTYPES_PATH)

    # Ontology query
    onto_query = AdaptiveOntologyQuery.from_file(config.TRIPLES_PATH, encoder)

    # Verbalizer + Scorer
    if verbalizer_type == "openai":
        verbalizer = CachedVerbalizer(OpenAIVerbalizer(config.OPENAI_MODEL), config.VERBALIZE_CACHE)
        scorer = OpenAIScorer(config.OPENAI_MODEL)
    elif verbalizer_type == "gemini":
        verbalizer = CachedVerbalizer(GeminiVerbalizer(config.GEMINI_MODEL), config.VERBALIZE_CACHE)
        scorer = GeminiScorer(config.GEMINI_MODEL)
    elif verbalizer_type == "template":
        verbalizer = CachedVerbalizer(TemplateVerbalizer(), config.VERBALIZE_CACHE)
        scorer = OpenAIScorer(config.OPENAI_MODEL)   # use OpenAI for scoring even with template
    else:  # llm (flan-t5)
        llm_verb = LLMVerbalizer(config.VERBALIZER_MODEL)
        verbalizer = CachedVerbalizer(llm_verb, config.VERBALIZE_CACHE)
        model, tokenizer = llm_verb.model, llm_verb.tokenizer
        scorer = LLMScorer(model=model, tokenizer=tokenizer)

    # Prompt builder
    builder = PromptBuilder.from_file(config.DEFINITIONS_PATH)

    return OntologyPromptPredictor(
        encoder=encoder,
        candidate_filter=filt,
        onto_query=onto_query,
        verbalizer=verbalizer,
        prompt_builder=builder,
        scorer=scorer,
        k_triples=k,
        top_n_candidates=top_n,
    )


def run(verbalizer_type: str = "template", k: int = 3, top_n: int = 10):
    set_seed(config.RANDOM_SEED)

    print(f"\n{'='*60}")
    print(f"Overall Experiment — verbalizer={verbalizer_type}, k={k}, top_n={top_n}")
    print(f"{'='*60}\n")

    test_instances = load_instances(os.path.join(config.PROCESSED_DIR, "test.json"))
    print(f"Test instances: {len(test_instances):,}")

    predictor = build_pipeline(verbalizer_type, k, top_n)

    y_true, y_pred = [], []
    t0 = time.time()

    for i, inst in enumerate(test_instances):
        result = predictor.predict(
            inst["event_mention"],
            inst["trigger"],
            inst["trigger_pos_start"],
        )
        y_true.append(inst["event_type"])
        y_pred.append(result["predicted"])

        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            print(f"  [{i+1}/{len(test_instances)}]  "
                  f"elapsed={elapsed:.0f}s  "
                  f"speed={elapsed/(i+1)*1000:.0f}ms/inst")

    metrics = compute_metrics(y_true, y_pred)
    elapsed = time.time() - t0

    print(f"\n{'='*60}")
    print("Results:")
    for k_name, v in metrics.items():
        print(f"  {k_name:20s}: {v*100:.2f}")
    print(f"  Total time: {elapsed:.1f}s")

    # Save results
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    result_path = os.path.join(
        config.RESULTS_DIR,
        f"overall_{verbalizer_type}_k{k}_top{top_n}.json"
    )
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump({
            "verbalizer": verbalizer_type, "k": k, "top_n": top_n,
            "metrics": metrics, "elapsed_sec": elapsed,
            "predictions": [
                {"gold": g, "pred": p}
                for g, p in zip(y_true, y_pred)
            ],
        }, f, ensure_ascii=False, indent=2)
    print(f"\nSaved → {result_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbalizer", default="gemini",
                        choices=["template", "llm", "gemini"])
    parser.add_argument("--k",     type=int, default=config.K_TRIPLES)
    parser.add_argument("--top-n", type=int, default=config.TOP_N_CANDIDATES)
    args = parser.parse_args()
    run(args.verbalizer, args.k, args.top_n)
