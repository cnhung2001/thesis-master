"""Module 3 — LLM Verbalizer.

Implementations:
  TemplateVerbalizer — fast, deterministic, fixed templates
  LLMVerbalizer      — context-aware, uses Flan-T5 (★ novelty)
  GeminiVerbalizer   — context-aware, uses Gemini API (no local GPU needed)
  CachedVerbalizer   — wraps any of the above, persists results to disk
"""
import hashlib
import json
import os
import torch


# ---------------------------------------------------------------------------
# A. Template Verbalizer (baseline)
# ---------------------------------------------------------------------------

class TemplateVerbalizer:
    TEMPLATES = {
        "BEFORE":   "{head} typically occurs before {tail}.",
        "AFTER":    "{head} typically occurs after {tail}.",
        "EQUAL":    "{head} and {tail} often occur simultaneously.",
        "CAUSE":    "{head} can cause or lead to {tail}.",
        "CAUSEDBY": "{head} is often caused by {tail}.",
        "SUBSUPER": "{head} is a specific type of {tail} event.",
        "SUPERSUB": "{head} is a broader category that includes {tail}.",
        "COSUPER":  "{head} and {tail} are similar types of events.",
    }

    def __init__(self, lang: str = "en"):
        self.lang = lang
        if lang == "vi":
            from src.vi_templates import TEMPLATES_VI
            self._templates = TEMPLATES_VI
        else:
            self._templates = self.TEMPLATES

    def verbalize(self, head: str, relation: str, tail: str,
                  sentence: str = None) -> str:
        template = self._templates.get(relation, "{head} relates to {tail}.")
        return template.format(head=head, tail=tail)


# ---------------------------------------------------------------------------
# B. LLM Verbalizer (★ novelty — context-aware)
# ---------------------------------------------------------------------------

class LLMVerbalizer:
    RELATION_MEANINGS = {
        "BEFORE":   "temporal — head event happens before tail event",
        "AFTER":    "temporal — head event happens after tail event",
        "EQUAL":    "temporal — both events happen simultaneously",
        "CAUSE":    "causal — head event causes tail event",
        "CAUSEDBY": "causal — head event is caused by tail event",
        "SUBSUPER": "hierarchical — head is a subtype of tail",
        "SUPERSUB": "hierarchical — head is a supertype of tail",
        "COSUPER":  "hierarchical — both share the same parent type",
    }

    PROMPT_TEMPLATE = (
        'Sentence: "{sentence}"\n\n'
        "Knowledge triple: ({head}, {relation}, {tail})\n"
        "Meaning: {meaning}\n\n"
        "Write ONE natural English sentence (15-25 words) explaining "
        "the {relation} relationship between {head} and {tail}, "
        "specifically relevant to the given sentence.\n"
        "Output only the sentence:"
    )

    def __init__(self, model_name: str = "google/flan-t5-large",
                 device=None, max_new_tokens: int = 60):
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        from src.utils import get_device
        self.device = device or get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def verbalize(self, head: str, relation: str, tail: str,
                  sentence: str) -> str:
        meaning = self.RELATION_MEANINGS.get(relation, "related to")
        prompt = self.PROMPT_TEMPLATE.format(
            sentence=sentence, head=head, relation=relation,
            tail=tail, meaning=meaning
        )
        inputs = self.tokenizer(
            prompt, return_tensors="pt",
            max_length=256, truncation=True
        ).to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                num_beams=4,
                do_sample=False,
            )
        return self.tokenizer.decode(out[0], skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# C. Cached Verbalizer (wraps A or B)
# ---------------------------------------------------------------------------

class CachedVerbalizer:
    def __init__(self, verbalizer, cache_path: str = "cache/verbalized.json"):
        self.verbalizer = verbalizer
        self.cache_path = cache_path
        if os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                self.cache = json.load(f)
        else:
            self.cache = {}

    def verbalize(self, head: str, relation: str, tail: str,
                  sentence: str) -> str:
        # Key on triple only (not sentence) so cache hits across all instances
        # that share the same ontology triple — bounded by 551 unique triples
        key = hashlib.md5(
            f"{head}|{relation}|{tail}".encode()
        ).hexdigest()
        if key not in self.cache:
            self.cache[key] = self.verbalizer.verbalize(head, relation, tail, sentence)
            os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(self.cache, f, ensure_ascii=False, indent=2)
        return self.cache[key]

    def flush(self):
        """Force-write cache to disk."""
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# D. Gemini Verbalizer (context-aware, API-based — no local GPU needed)
# ---------------------------------------------------------------------------

class GeminiVerbalizer:
    """
    Context-aware verbalizer using Google Gemini REST API.
    Functionally identical to LLMVerbalizer but calls the API instead of
    running a local model — practical when GPU/RAM is limited.

    Uses REST API directly (compatible with Python 3.8).
    Requires GEMINI_API_KEY in environment (or .env file).
    """

    RELATION_MEANINGS = {
        "BEFORE":   "temporal — head event happens before tail event",
        "AFTER":    "temporal — head event happens after tail event",
        "EQUAL":    "temporal — both events happen simultaneously",
        "CAUSE":    "causal — head event causes tail event",
        "CAUSEDBY": "causal — head event is caused by tail event",
        "SUBSUPER": "hierarchical — head is a subtype of tail",
        "SUPERSUB": "hierarchical — head is a supertype of tail",
        "COSUPER":  "hierarchical — both share the same parent type",
    }

    PROMPT_TEMPLATE = (
        'Sentence: "{sentence}"\n\n'
        "Knowledge triple: ({head}, {relation}, {tail})\n"
        "Meaning: {meaning}\n\n"
        "Write ONE natural English sentence (15-25 words) explaining "
        "the {relation} relationship between {head} and {tail}, "
        "specifically relevant to the given sentence.\n"
        "Output only the sentence, nothing else."
    )

    def __init__(self, model_name: str = "gemini-2.0-flash", api_key: str = None):
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass

        import requests as _req
        self._requests = _req
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY not found. Set it in .env or pass api_key=...")
        self.url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={self.api_key}"
        )
        self.gen_cfg = {"temperature": 0.0, "maxOutputTokens": 60}

    def _call(self, prompt: str) -> str:
        import time
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": self.gen_cfg,
        }
        for attempt in range(5):
            resp = self._requests.post(self.url, json=payload, timeout=30)
            if resp.status_code == 429:
                wait = 2 ** attempt  # 1, 2, 4, 8, 16 seconds
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        resp.raise_for_status()  # raise after all retries exhausted

    def verbalize(self, head: str, relation: str, tail: str, sentence: str) -> str:
        meaning = self.RELATION_MEANINGS.get(relation, "related to")
        prompt = self.PROMPT_TEMPLATE.format(
            sentence=sentence, head=head, relation=relation,
            tail=tail, meaning=meaning,
        )
        return self._call(prompt)


# ---------------------------------------------------------------------------
# E. OpenAI Verbalizer (context-aware, API-based)
# ---------------------------------------------------------------------------

class OpenAIVerbalizer:
    """
    Context-aware verbalizer using OpenAI Chat Completions API.
    Drop-in replacement for GeminiVerbalizer.

    Requires OPENAI_API_KEY in environment (or .env file).
    """

    RELATION_MEANINGS = {
        "BEFORE":   "temporal — head event happens before tail event",
        "AFTER":    "temporal — head event happens after tail event",
        "EQUAL":    "temporal — both events happen simultaneously",
        "CAUSE":    "causal — head event causes tail event",
        "CAUSEDBY": "causal — head event is caused by tail event",
        "SUBSUPER": "hierarchical — head is a subtype of tail",
        "SUPERSUB": "hierarchical — head is a supertype of tail",
        "COSUPER":  "hierarchical — both share the same parent type",
    }

    PROMPT_TEMPLATE = (
        'Sentence: "{sentence}"\n\n'
        "Knowledge triple: ({head}, {relation}, {tail})\n"
        "Meaning: {meaning}\n\n"
        "Write ONE natural English sentence (15-25 words) explaining "
        "the {relation} relationship between {head} and {tail}, "
        "specifically relevant to the given sentence.\n"
        "Output only the sentence, nothing else."
    )

    def __init__(self, model_name: str = "gpt-4o-mini", api_key: str = None,
                 lang: str = "en"):
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass

        import time as _time
        from openai import OpenAI
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY not found. Set it in .env or pass api_key=...")
        self.client = OpenAI(api_key=key, max_retries=0, timeout=120.0)
        self.model_name = model_name
        self._last_call = 0.0
        self._min_interval = 2.0   # verbalize outputs are short (15-25 words) → faster throughput
        self._time = _time
        self.lang = lang
        if lang == "vi":
            from src.vi_templates import VERBALIZER_PROMPT_VI, RELATION_MEANINGS_VI
            self._prompt_template = VERBALIZER_PROMPT_VI
            self._relation_meanings = RELATION_MEANINGS_VI
        else:
            self._prompt_template = self.PROMPT_TEMPLATE
            self._relation_meanings = self.RELATION_MEANINGS

    def verbalize(self, head: str, relation: str, tail: str, sentence: str) -> str:
        # Sanitize to prevent JSON payload issues with special characters
        sentence = sentence.replace('"', "'").replace('\n', ' ').replace('\r', ' ').replace('\\', ' ')
        meaning = self._relation_meanings.get(relation, "related to")
        prompt = self._prompt_template.format(
            sentence=sentence, head=head, relation=relation,
            tail=tail, meaning=meaning,
        )
        # Throttle to share rate limit budget with scorer
        elapsed = self._time.time() - self._last_call
        if elapsed < self._min_interval:
            self._time.sleep(self._min_interval - elapsed)
        for attempt in range(6):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    max_completion_tokens=2048,
                )
                break
            except Exception as e:
                err = str(e).lower()
                if "rate_limit" in err or "429" in err or "rate limit" in err:
                    wait = min(20 * (2 ** attempt), 240)
                    print(f"  [Verb-RateLimit] attempt={attempt} wait={wait}s", flush=True)
                    self._time.sleep(wait)
                elif "timeout" in err or "timed out" in err:
                    wait = min(10 * (2 ** attempt), 120)
                    print(f"  [Verb-Timeout] attempt={attempt} wait={wait}s", flush=True)
                    self._time.sleep(wait)
                else:
                    raise
        self._last_call = self._time.time()
        return response.choices[0].message.content.strip()
