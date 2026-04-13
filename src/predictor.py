"""Full pipeline predictor — supports both pointwise and listwise scoring modes."""
from src.encoder import InstanceEncoder
from src.ontology_query import AdaptiveOntologyQuery
from src.prompt_builder import PromptBuilder
from src.scorer import CandidateFilter


def _sanitize(text: str) -> str:
    """Remove characters that can break JSON payloads."""
    return text.replace('"', "'").replace('\n', ' ').replace('\r', ' ').replace('\\', ' ')


class OntologyPromptPredictor:
    """
    Runs the full inference pipeline for a single instance.

    Two candidate-filter modes (set via ontoed_filter param):
      - OntoEDFilter (preferred): uses fine-tuned BERT + OntoED classifier logits
      - CandidateFilter (fallback): cosine similarity to prototype centroids

    Two scoring modes (auto-detected from scorer type):
      - Pointwise (OpenAIScorer / LLMScorer): 10 API calls per instance
      - Listwise (OpenAIListwiseScorer): 1 API call per instance  <- preferred
    """

    def __init__(
        self,
        encoder: InstanceEncoder,
        candidate_filter: CandidateFilter,
        onto_query: AdaptiveOntologyQuery,
        verbalizer,
        prompt_builder: PromptBuilder,
        scorer,
        k_triples: int = 3,
        top_n_candidates: int = 10,
        hierarchical: bool = False,
        parent_confidence_gap: float = 0.02,
        ontoed_filter=None,
    ):
        self.encoder    = encoder
        self.filter     = candidate_filter
        self.query      = onto_query
        self.verbalizer = verbalizer
        self.builder    = prompt_builder
        self.scorer     = scorer
        self.k          = k_triples
        self.top_n      = top_n_candidates
        self._hierarchical  = hierarchical
        self._parent_gap    = parent_confidence_gap
        self._ontoed_filter = ontoed_filter   # OntoEDFilter or None

        # Detect listwise mode
        self._listwise = hasattr(scorer, "rank")

    def predict(self, sentence: str, trigger: str,
                trigger_pos_start: int,
                tokens: list = None, trigger_end: int = None) -> dict:
        """
        Returns:
            predicted:  event_type string
            scores:     dict mapping candidate event_type -> score
            candidates: ordered list of candidates
        """
        sentence = _sanitize(sentence)
        trigger  = _sanitize(trigger)

        # Module 2 — candidate selection
        if self._ontoed_filter is not None and tokens is not None:
            # Use OntoED classifier logits (correct embedding space)
            t_end = trigger_end if trigger_end is not None else trigger_pos_start + 1
            candidates, enc = self._ontoed_filter.filter(
                tokens, trigger_pos_start, t_end, top_n=self.top_n
            )
        else:
            # Fallback: encode raw string + cosine similarity
            enc = self.encoder.encode(sentence, trigger_pos_start)
            if self._hierarchical:
                parents = self.filter.filter_parent(
                    enc["cls_vec"], top_k=1,
                    confidence_gap=self._parent_gap,
                )
                candidates = []
                for parent in parents:
                    candidates += self.filter.get_subtypes_of_parent(parent)
            else:
                candidates = self.filter.filter_with_sibling_expansion(
                    enc["cls_vec"], top_n=self.top_n
                )

        # Module 3 — query triples + verbalize for every candidate
        verbalized_per_candidate = {}
        for et in candidates:
            triples = self.query.query(enc["cls_vec"], et, k=self.k)
            verbalized_per_candidate[et] = [
                self.verbalizer.verbalize(h, r, t, sentence)
                for h, r, t in triples
            ]

        if self._listwise:
            # Module 4+5 — single listwise call
            scores = self.scorer.rank(
                sentence=sentence,
                trigger=trigger,
                candidates=candidates,
                definitions=self.builder.definitions,
                verbalized_per_candidate=verbalized_per_candidate,
            )
        else:
            # Module 4+5 — pointwise: one call per candidate
            scores = {}
            for et in candidates:
                prompt = self.builder.build(
                    sentence, trigger, et, verbalized_per_candidate[et]
                )
                scores[et] = self.scorer.score(prompt)

        predicted = max(scores, key=scores.get) if scores else candidates[0]

        return {
            "predicted":  predicted,
            "scores":     scores,
            "candidates": candidates,
        }

    def predict_batch(self, instances: list) -> list:
        results = []
        for inst in instances:
            tp = inst.get("trigger_pos")
            t_end = tp[1] if isinstance(tp, list) and len(tp) > 1 else inst["trigger_pos_start"] + 1
            result = self.predict(
                inst["event_mention"],
                inst["trigger"],
                inst["trigger_pos_start"],
                tokens=inst.get("event_mention_tokens"),
                trigger_end=t_end,
            )
            if "event_type" in inst:
                result["gold"] = inst["event_type"]
            results.append(result)
        return results
