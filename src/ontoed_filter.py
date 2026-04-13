"""
OntoED-based candidate filter.

Uses the fine-tuned BERT encoder + learned prototypes from OntoED,
with the SAME scoring metric OntoED uses: negative squared L2 distance.

  logits[i] = -||pooler_output - proto_embedding[i]||^2

This exactly matches the OntoED forward pass (Proto.__batch_dist__).
"""
import codecs
import json
import torch
from safetensors import safe_open


class OntoEDFilter:
    """
    Wraps OntoED's nearest-prototype classifier on top of fine-tuned BERT.
    Provides top-N candidate selection by neg-L2-distance score.
    """

    def __init__(self, checkpoint_dir: str, label_path: str, encoder):
        """
        Args:
            checkpoint_dir: path to OntoED history_model directory
            label_path:     path to event_dict_test_data.json (defines label order)
            encoder:        InstanceEncoder (loaded from same checkpoint)
        """
        self.encoder = encoder

        # Load ordered label list (same order used during OntoED training)
        with codecs.open(label_path, "r", "utf-8") as f:
            data = json.loads(f.read())
        self.labels = list(data.keys())   # index i -> event_type string

        # Load learned prototype embeddings from checkpoint
        with safe_open(
            f"{checkpoint_dir}/model.safetensors", framework="pt", device="cpu"
        ) as f:
            self.proto_weight = f.get_tensor("proto.prototypes.weight")  # [100, 768]

    def get_logits(self, tokens: list, trigger_start: int, trigger_end: int):
        """
        Run encoder (OntoED format) then compute neg-L2 logits.
        Returns (logits [100], enc dict).
        """
        enc = self.encoder.encode_ontoed(tokens, trigger_start, trigger_end)
        instance_emb = enc["cls_vec"]  # [768] — pooler output

        # Negative squared L2 distance (same as OntoED's Proto forward)
        # dist[i] = ||instance_emb - proto_weight[i]||^2
        diff   = self.proto_weight - instance_emb.unsqueeze(0)  # [100, 768]
        dist   = (diff ** 2).sum(dim=1)                          # [100]
        logits = -dist                                            # higher = closer

        return logits, enc

    def filter(self, tokens: list, trigger_start: int, trigger_end: int,
               top_n: int = 10):
        """
        Returns (top_n event type strings, full enc dict).
        Ranked by OntoED's negative L2 distance (descending).
        """
        logits, enc = self.get_logits(tokens, trigger_start, trigger_end)
        top_idx    = logits.topk(top_n).indices.tolist()
        candidates = [self.labels[i] for i in top_idx]
        return candidates, enc

    def top1(self, tokens: list, trigger_start: int, trigger_end: int):
        """Returns (best event type string, full enc dict)."""
        candidates, enc = self.filter(tokens, trigger_start, trigger_end, top_n=1)
        return candidates[0], enc
