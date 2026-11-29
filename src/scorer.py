"""Module 5 — Candidate Filter + LLM Scorer.

CandidateFilter:  prototype-based nearest-neighbour filter (selects top-N candidates).
LLMScorer:        uses a seq2seq LLM to parse a confidence score [0, 1] from a prompt.
"""
import re
import json
import time
import torch
import torch.nn.functional as F
from collections import defaultdict


# ---------------------------------------------------------------------------
# Candidate Filter (prototype similarity)
# ---------------------------------------------------------------------------

class CandidateFilter:
    """
    For each event type, maintains a prototype vector (mean of training
    instance trigger_vecs). At inference, returns the top-N closest types
    by cosine similarity with the query trigger_vec.
    """

    def __init__(self):
        self.prototypes: dict[str, torch.Tensor] = {}

    def build_prototypes(self, instances: list, encoder) -> None:
        """
        Compute prototype vectors from a list of training instances.

        Args:
            instances: flat list of instance dicts (with 'event_mention',
                       'trigger_pos_start', 'event_type')
            encoder:   InstanceEncoder
        """
        print("[CandidateFilter] Building prototypes …")
        vecs_by_type: dict[str, list] = defaultdict(list)

        for inst in instances:
            enc = encoder.encode(inst["event_mention"], inst["trigger_pos_start"])
            vecs_by_type[inst["event_type"]].append(enc["trigger_vec"])

        for etype, vecs in vecs_by_type.items():
            self.prototypes[etype] = torch.stack(vecs).mean(dim=0)

        print(f"[CandidateFilter] Built {len(self.prototypes)} prototypes.")

    def filter(self, trigger_vec: torch.Tensor, top_n: int = 10) -> list:
        """
        Return the top_n event types closest to trigger_vec.

        Args:
            trigger_vec: tensor(hidden,)
            top_n:       number of candidates to return

        Returns:
            list of event_type strings, sorted by descending similarity
        """
        if not self.prototypes:
            raise RuntimeError("Call build_prototypes() before filter().")

        types = list(self.prototypes.keys())
        proto_mat = torch.stack([self.prototypes[t] for t in types])  # (N, H)
        query = trigger_vec.unsqueeze(0)                               # (1, H)

        # Negative L2 distance (higher = closer) — works better than cosine
        # in high-dimensional BERT embedding space where cosine sims cluster near 0
        diff = proto_mat - query                                        # (N, H)
        neg_dist = -(diff ** 2).sum(dim=1)                             # (N,)
        top_n = min(top_n, len(types))
        top_idx = torch.topk(neg_dist, top_n).indices.tolist()
        return [types[i] for i in top_idx]

    def filter_with_sibling_expansion(self, trigger_vec: torch.Tensor,
                                       top_n: int = 10) -> list:
        """
        Returns top_n flat candidates plus all siblings (same parent type)
        of the top-1 candidate.

        Rationale: the flat filter may miss fine-grained subtypes that are
        semantically close to each other (e.g. all Justice.* types look
        similar to "sentenced/convicted"). By always including every sibling
        of the most-likely parent type, we guarantee the gold is reachable
        for any correctly-identified parent type — without adding noisy
        cross-parent candidates.
        """
        if not self.prototypes:
            raise RuntimeError("Call build_prototypes() before filter().")

        flat = self.filter(trigger_vec, top_n=top_n)
        if not flat:
            return flat

        top1_parent = flat[0].split(".")[0]
        siblings = [
            et for et in self.prototypes
            if et.split(".")[0] == top1_parent and et not in flat
        ]
        return flat + siblings

    # ------------------------------------------------------------------
    # Hierarchical (parent-level) filtering
    # ------------------------------------------------------------------

    def build_parent_prototypes(self) -> None:
        """
        Derive parent-level prototypes by averaging all subtype prototypes
        within each parent.  Called automatically by filter_parent().
        """
        from collections import defaultdict
        parent_vecs: dict[str, list] = defaultdict(list)
        for etype, vec in self.prototypes.items():
            parent_vecs[etype.split(".")[0]].append(vec)
        self.parent_prototypes: dict[str, torch.Tensor] = {
            parent: torch.stack(vecs).mean(dim=0)
            for parent, vecs in parent_vecs.items()
        }

    def filter_parent(self, trigger_vec: torch.Tensor,
                      top_k: int = 1,
                      confidence_gap: float = 0.02) -> list:
        """
        Return the top-k parent types by cosine similarity.

        If top_k==1 but the gap between the #1 and #2 parent scores is
        smaller than confidence_gap, returns BOTH parents so the caller
        can expand to subtypes of both (safety net for borderline cases).

        Args:
            trigger_vec:      tensor(hidden,)
            top_k:            how many parents to return (default 1)
            confidence_gap:   minimum similarity gap to be confident in top-1

        Returns:
            list of parent-type strings (e.g. ["Conflict"] or ["Conflict","Justice"])
        """
        if not hasattr(self, "parent_prototypes") or not self.parent_prototypes:
            self.build_parent_prototypes()

        parents = list(self.parent_prototypes.keys())
        proto_mat = torch.stack([self.parent_prototypes[p] for p in parents])
        query = trigger_vec.unsqueeze(0)
        sims = F.cosine_similarity(query, proto_mat, dim=1)

        n_fetch = min(max(top_k, 2), len(parents))
        top_idx = torch.topk(sims, n_fetch).indices.tolist()
        top_sims = [sims[i].item() for i in top_idx]

        if top_k == 1 and len(top_sims) >= 2 and (top_sims[0] - top_sims[1]) < confidence_gap:
            return [parents[top_idx[0]], parents[top_idx[1]]]
        return [parents[top_idx[i]] for i in range(min(top_k, len(top_idx)))]

    def get_subtypes_of_parent(self, parent: str) -> list:
        """Return all known event types whose parent matches `parent`."""
        return [et for et in self.prototypes if et.split(".")[0] == parent]

    def save(self, path: str) -> None:
        torch.save(self.prototypes, path)

    def load(self, path: str) -> None:
        self.prototypes = torch.load(path, map_location="cpu")


# ---------------------------------------------------------------------------
# LLM Scorer
# ---------------------------------------------------------------------------

class LLMScorer:
    """
    Uses a seq2seq LLM (Flan-T5) to score how well a prompt matches.
    Parses the model's output for a float in [0, 1].
    """

    def __init__(self, model=None, tokenizer=None,
                 model_name: str = "google/flan-t5-large",
                 device=None, max_new_tokens: int = 10):
        """
        Can either receive pre-loaded (model, tokenizer) or load by model_name.
        Passing pre-loaded objects avoids duplicate GPU memory usage when the
        same model is used for both verbalization and scoring.
        """
        if model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer
            self.device = next(model.parameters()).device
        else:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            from src.utils import get_device
            self.device = device or get_device()
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
            self.model.eval()

        self.max_new_tokens = max_new_tokens

    def score(self, prompt: str) -> float:
        """
        Run the prompt through the LLM and parse a float confidence score.
        Falls back to 0.8 (yes) or 0.2 (no) if no number is found.
        """
        inputs = self.tokenizer(
            prompt, return_tensors="pt",
            max_length=512, truncation=True,
        ).to(self.device)

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        response = self.tokenizer.decode(out[0], skip_special_tokens=True).strip()
        nums = re.findall(r"[01]?\.\d+|[01]", response)
        if nums:
            return max(0.0, min(1.0, float(nums[0])))
        return 0.8 if "yes" in response.lower() else 0.2


# ---------------------------------------------------------------------------
# Gemini Scorer (API-based — no local GPU needed)
# ---------------------------------------------------------------------------

class GeminiScorer:
    """
    Uses Google Gemini REST API to score a prompt and parse a confidence float [0,1].
    Drop-in replacement for LLMScorer — uses REST API (Python 3.8 compatible).

    Requires GEMINI_API_KEY in environment (or .env file).
    """

    def __init__(self, model_name: str = "gemini-2.0-flash", api_key: str = None):
        import os
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass

        import requests as _req
        self._requests = _req
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY not found. Set it in .env or pass api_key=...")
        self.url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={key}"
        )
        self.gen_cfg = {"temperature": 0.0, "maxOutputTokens": 10}

    def score(self, prompt: str) -> float:
        import time
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": self.gen_cfg,
        }
        for attempt in range(5):
            resp = self._requests.post(self.url, json=payload, timeout=30)
            if resp.status_code == 429:
                wait = 2 ** attempt
                time.sleep(wait)
                continue
            resp.raise_for_status()
            break
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        nums = re.findall(r"[01]?\.\d+|[01]", text)
        if nums:
            return max(0.0, min(1.0, float(nums[0])))
        return 0.8 if "yes" in text.lower() else 0.2


# ---------------------------------------------------------------------------
# OpenAI Scorer (API-based — drop-in replacement for GeminiScorer)
# ---------------------------------------------------------------------------

class OpenAIScorer:
    """
    Pointwise scorer — kept for compatibility.
    For production use, prefer OpenAIListwiseScorer (1 call/instance).
    """

    def __init__(self, model_name: str = "gpt-5-nano", api_key: str = None):
        import os
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass

        from openai import OpenAI
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY not found. Set it in .env or pass api_key=...")
        self.client = OpenAI(api_key=key)
        self.model_name = model_name

    def score(self, prompt: str) -> float:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=2048,
        )
        text = response.choices[0].message.content.strip()
        nums = re.findall(r"[01]?\.\d+|[01]", text)
        if nums:
            return max(0.0, min(1.0, float(nums[0])))
        return 0.8 if "yes" in text.lower() else 0.2


# ---------------------------------------------------------------------------
# OpenAI Listwise Scorer — 1 API call per instance (much faster)
# ---------------------------------------------------------------------------

class OpenAIListwiseScorer:
    """
    Ranks ALL candidate event types in a single API call.
    Instead of N pointwise scores, asks the model to pick the best type directly.

    This reduces API calls from 10x per instance to 1x per instance,
    cutting latency ~10x for reasoning models like GPT-5-nano.

    Requires OPENAI_API_KEY in environment (or .env file).
    """

    # Used when BERT is highly uncertain (gap < 1, same parent): contrastive head-to-head.
    # Binary choice between two same-parent sub-types (proven: LLM 52.8% > OntoED 50.5%).
    PROMPT_CONTRASTIVE = (
        'Sentence: "{sentence}"\n'
        'Trigger word: "{trigger}"\n\n'
        "Both candidates belong to the {parent} event family. "
        "Decide which sub-type better describes the trigger:\n\n"
        "OPTION A — {type_a}\n"
        "  Definition: {def_a}\n"
        "  Ontology context: {know_a}\n\n"
        "OPTION B — {type_b}\n"
        "  Definition: {def_b}\n"
        "  Ontology context: {know_b}\n\n"
        "Focus only on the trigger word \"{trigger}\" in the sentence above.\n"
        "Step 1 — What specific action does \"{trigger}\" denote here?\n"
        "Step 2 — Which definition (A or B) captures that specific action more precisely?\n"
        "Output ONLY the exact event type name (either \"{type_a}\" or \"{type_b}\"), nothing else."
    )

    def __init__(self, model_name: str = "gpt-5-nano", api_key: str = None,
                 lang: str = "en"):
        import os
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass

        from openai import OpenAI
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY not found. Set it in .env or pass api_key=...")
        self.client = OpenAI(api_key=key, max_retries=0, timeout=90.0)
        self.model_name = model_name
        self._last_call = 0.0
        self._min_interval = 1.0   # gpt-4o-mini supports higher RPM
        self.lang = lang
        if lang == "vi":
            from src.vi_templates import PROMPT_CONTRASTIVE_VI, PROMPT_STANDARD_VI
            self._prompt_contrastive = PROMPT_CONTRASTIVE_VI
            self._prompt_standard_vi = PROMPT_STANDARD_VI
        else:
            self._prompt_contrastive = self.PROMPT_CONTRASTIVE

    def rank(self, sentence: str, trigger: str,
             candidates: list, definitions: dict,
             verbalized_per_candidate: dict,
             gap: float = None) -> dict:
        """
        Single API call to rank all candidates.

        Args:
            sentence:                  input sentence
            trigger:                   trigger word
            candidates:                list of event type strings
            definitions:               dict mapping type -> definition string
            verbalized_per_candidate:  dict mapping type -> list of verbalized triple strings
            gap:                       OntoED confidence gap (top1_score - top2_score)

        Returns:
            dict mapping event_type -> score (winner=1.0, others=0.0)
        """
        sentence_clean = sentence.replace('"', "'")
        effective_gap = gap if gap is not None else 0.0

        if effective_gap < 1.0 and len(candidates) >= 2:
            # Contrastive: binary head-to-head between top-2 only
            type_a, type_b = candidates[0], candidates[1]
            parent = type_a.split(".")[0]
            def_a  = definitions.get(type_a, f"An event of type {type_a}.")
            def_b  = definitions.get(type_b, f"An event of type {type_b}.")
            verbs_a = verbalized_per_candidate.get(type_a, [])
            verbs_b = verbalized_per_candidate.get(type_b, [])
            know_a = "; ".join(verbs_a) if verbs_a else "no additional context"
            know_b = "; ".join(verbs_b) if verbs_b else "no additional context"
            prompt = self._prompt_contrastive.format(
                sentence=sentence_clean,
                trigger=trigger,
                parent=parent,
                type_a=type_a, def_a=def_a, know_a=know_a,
                type_b=type_b, def_b=def_b, know_b=know_b,
            )
        else:
            # Standard ranking for gap >= 1 (fallback — should not be called with threshold=1.0)
            lines = []
            for i, et in enumerate(candidates, 1):
                defn = definitions.get(et, f"An event of type {et}.")
                verbs = verbalized_per_candidate.get(et, [])
                knowledge = "; ".join(verbs) if verbs else "no additional knowledge"
                rank_tag = " [BERT top choice]" if i == 1 else (" [2nd choice]" if i == 2 else "")
                lines.append(
                    f"{i}. {et}{rank_tag}\n"
                    f"   Definition: {defn}\n"
                    f"   Knowledge: {knowledge}"
                )
            candidates_block = "\n".join(lines)
            if self.lang == "vi":
                prompt = self._prompt_standard_vi.format(
                    sentence=sentence_clean, trigger=trigger,
                    candidates_block=candidates_block
                )
            else:
                prompt = (
                    'Sentence: "{sentence}"\nTrigger word: "{trigger}"\n\n'
                    "Candidate event types (rank 1 = top BERT prediction):\n{candidates_block}\n\n"
                    "Step 1 — What does \"{trigger}\" literally mean here?\n"
                    "Step 2 — BERT is correct ~88% of the time. Only override rank-1 if clearly wrong.\n"
                    "Output ONLY the exact event type name from the list above, nothing else."
                ).format(
                    sentence=sentence_clean, trigger=trigger, candidates_block=candidates_block
                )

        # Throttle to avoid rate limits
        elapsed = time.time() - self._last_call
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)

        def _sanitize(text: str) -> str:
            """Strip control characters and non-UTF-8-safe bytes."""
            return "".join(
                c for c in text
                if ord(c) >= 32 or c in "\t\n"
            )

        active_prompt = prompt
        for attempt in range(6):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": active_prompt}],
                    max_completion_tokens=64,
                    temperature=0.0,
                )
                break
            except Exception as e:
                err = str(e).lower()
                if "rate_limit" in err or "429" in err or "rate limit" in err:
                    wait = min(20 * (2 ** attempt), 240)
                    print(f"  [RateLimit] attempt={attempt} wait={wait}s | {str(e)[:80]}", flush=True)
                    time.sleep(wait)
                elif "timeout" in err or "timed out" in err:
                    if attempt >= 2:  # Give up after 3 timeout attempts
                        print(f"  [Timeout] giving up after {attempt+1} attempts", flush=True)
                        raise
                    wait = 15 * (attempt + 1)
                    print(f"  [Timeout] attempt={attempt} wait={wait}s", flush=True)
                    time.sleep(wait)
                elif "400" in err or "bad_request" in err or "parse" in err.lower():
                    if attempt == 0:
                        # Retry with aggressively sanitized prompt (ASCII-only)
                        active_prompt = _sanitize(prompt).encode("ascii", "replace").decode("ascii")
                        print(f"  [BadRequest] sanitizing prompt, retry …", flush=True)
                    else:
                        # Give up — fall back to first candidate
                        print(f"  [BadRequest] giving up, using fallback candidate", flush=True)
                        self._last_call = time.time()
                        scores = {et: 0.0 for et in candidates}
                        scores[candidates[0]] = 1.0
                        return scores
                elif "connection" in err or "connection error" in err or "apicconnection" in err:
                    wait = min(10 * (2 ** attempt), 60)
                    print(f"  [ConnectionError] attempt={attempt} wait={wait}s", flush=True)
                    time.sleep(wait)
                else:
                    raise
        self._last_call = time.time()
        predicted_text = response.choices[0].message.content.strip()

        # Match response to a candidate (exact or partial)
        scores = {et: 0.0 for et in candidates}
        matched = None
        for et in candidates:
            if et.lower() == predicted_text.lower():
                matched = et
                break
        if matched is None:
            # Partial match fallback
            for et in candidates:
                if et.lower() in predicted_text.lower() or \
                   predicted_text.lower() in et.lower():
                    matched = et
                    break
        if matched is None:
            # Last resort: pick first candidate
            matched = candidates[0]

        scores[matched] = 1.0
        return scores
