"""Module 4 — Prompt Builder.

Assembles the full scoring prompt from:
  sentence, trigger, candidate event type, its definition,
  and the verbalized ontology triples.
"""
import json


class PromptBuilder:

    TEMPLATE = (
        'Sentence: "{sentence}"\n'
        'Trigger: "{trigger}"\n'
        "Event type: {event_type} — {definition}\n"
        "Knowledge:\n{knowledge}\n\n"
        'Does "{trigger}" trigger {event_type}? '
        "Output ONLY a score 0.0-1.0."
    )

    def __init__(self, definitions: dict, lang: str = "en"):
        """
        Args:
            definitions: mapping from event_type string → short definition string
            lang: "en" or "vi"
        """
        self.definitions = definitions
        self.lang = lang
        if lang == "vi":
            from src.vi_templates import PROMPT_BUILDER_TEMPLATE_VI
            self._template = PROMPT_BUILDER_TEMPLATE_VI
        else:
            self._template = self.TEMPLATE

    def build(self, sentence: str, trigger: str, event_type: str,
              verbalized_triples: list) -> str:
        definition = self.definitions.get(
            event_type, f"An event of type {event_type}."
        )
        if verbalized_triples:
            knowledge = "\n".join(f"- {d}" for d in verbalized_triples)
        else:
            knowledge = "- No additional knowledge available."

        return self._template.format(
            sentence=sentence,
            trigger=trigger,
            event_type=event_type,
            definition=definition,
            knowledge=knowledge,
        )

    @classmethod
    def from_file(cls, definitions_path: str, lang: str = "en"):
        with open(definitions_path, encoding="utf-8") as f:
            definitions = json.load(f)
        return cls(definitions, lang=lang)
