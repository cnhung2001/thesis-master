"""Module 1 — Instance Encoder (fine-tuned BERT from OntoED)."""
import torch
from transformers import AutoTokenizer, AutoModel
from src.utils import get_device


class InstanceEncoder:
    def __init__(self, model_name: str = "roberta-base", max_length: int = 128):
        self.device = get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.max_length = max_length

    def encode_ontoed(self, tokens: list, trigger_start: int, trigger_end: int) -> dict:
        """
        Encode using OntoED's exact format: wrap trigger with [<trigger>] markers.
        This matches how the fine-tuned BERT was trained.

        Args:
            tokens:        pre-tokenized word list (event_mention_tokens)
            trigger_start: word-level start index (inclusive)
            trigger_end:   word-level end index (exclusive)

        Returns:
            dict with cls_vec (pooler_output) and trigger_vec
        """
        textL   = self.tokenizer.tokenize(" ".join(tokens[:trigger_start]))
        textTrg = self.tokenizer.tokenize(" ".join(tokens[trigger_start:trigger_end]))
        textR   = self.tokenizer.tokenize(" ".join(tokens[trigger_end:]))
        text_tokens = textL + ["[<trigger>]"] + textTrg + ["[</trigger>]"] + textR

        # Truncate to max_length - 2 (for [CLS] and [SEP])
        max_tokens = self.max_length - 2
        if len(text_tokens) > max_tokens:
            text_tokens = text_tokens[:max_tokens]

        input_ids = (
            [self.tokenizer.cls_token_id]
            + self.tokenizer.convert_tokens_to_ids(text_tokens)
            + [self.tokenizer.sep_token_id]
        )
        attention_mask = [1] * len(input_ids)
        token_type_ids = [0] * len(input_ids)

        input_ids      = torch.tensor([input_ids],      device=self.device)
        attention_mask = torch.tensor([attention_mask], device=self.device)
        token_type_ids = torch.tensor([token_type_ids], device=self.device)

        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )

        hidden = outputs.last_hidden_state
        pooler = outputs.pooler_output[0].clone().cpu() if outputs.pooler_output is not None \
                 else hidden[0, 0, :].clone().cpu()

        # Trigger position = 1 + len(textL) + 1 (skip CLS and [<trigger>] marker)
        trigger_token_pos = 1 + len(textL) + 1
        if trigger_token_pos >= hidden.size(1):
            trigger_token_pos = 0

        return {
            "cls_vec":     pooler,
            "trigger_vec": hidden[0, trigger_token_pos, :].clone().cpu(),
        }

    def encode(self, sentence: str, trigger_pos_start: int) -> dict:
        """
        Encode a sentence and return CLS + trigger representations.

        Args:
            sentence:          raw sentence string
            trigger_pos_start: word-level index of the trigger token (0-based)

        Returns:
            dict with:
                cls_vec:     tensor(hidden,)  — full-sentence representation
                trigger_vec: tensor(hidden,)  — trigger word representation
        """
        inputs = self.tokenizer(
            sentence,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        hidden = outputs.last_hidden_state  # (1, seq_len, hidden)
        # pooler_output = Linear(Tanh(CLS)) — matches OntoED's instance_embedding
        pooler = outputs.pooler_output[0].clone().cpu() if outputs.pooler_output is not None \
                 else hidden[0, 0, :].clone().cpu()

        # Map word position → first sub-token position
        word_ids = inputs.word_ids(batch_index=0)
        token_pos = None
        for i, wid in enumerate(word_ids):
            if wid == trigger_pos_start:
                token_pos = i
                break

        if token_pos is None:
            # Fallback: use CLS if trigger is truncated
            token_pos = 0

        return {
            "cls_vec":     pooler,
            "trigger_vec": hidden[0, token_pos, :].clone().cpu(),
        }

    def encode_text(self, text: str) -> torch.Tensor:
        """Encode a short text fragment (e.g. a triple string) → CLS vector."""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=64,
            truncation=True,
        ).to(self.device)
        with torch.no_grad():
            out = self.model(**inputs)
        return out.last_hidden_state[0, 0, :].clone().cpu()

    def encode_batch(self, sentences: list, trigger_positions: list) -> list:
        """Encode a list of (sentence, trigger_pos) pairs. Returns list of dicts."""
        return [
            self.encode(s, t)
            for s, t in zip(sentences, trigger_positions)
        ]
