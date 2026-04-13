"""Module 2 — Adaptive Ontology Query.

Selects the top-K triples most relevant to a given event type AND the
current input sentence (via cosine similarity of pre-computed embeddings).
"""
import json
import torch
import torch.nn.functional as F


class AdaptiveOntologyQuery:
    """
    Pre-computes embeddings for all triples at init time.
    At query time, returns top-K triples for a given event_type
    sorted by cosine similarity with the input sentence vector.
    """

    def __init__(self, triples: list, encoder):
        """
        Args:
            triples: list of [head, relation, tail] string lists
            encoder: InstanceEncoder (used for encode_text)
        """
        self.triples = triples
        self._build_index(encoder)

    def _build_index(self, encoder):
        """Pre-compute a CLS embedding for each triple's text representation."""
        print(f"[AdaptiveOntologyQuery] Pre-computing embeddings for {len(self.triples)} triples …")
        self.triple_keys = []
        self.triple_vecs = []
        for t in self.triples:
            h, r, tail = t[0], t[1], t[2]
            text = f"{h} {r} {tail}"
            vec = encoder.encode_text(text)
            self.triple_keys.append(tuple(t))
            self.triple_vecs.append(vec)
        # Stack into matrix for fast batched cosine similarity
        self.vec_matrix = torch.stack(self.triple_vecs, dim=0)  # (N_triples, hidden)
        print("[AdaptiveOntologyQuery] Done.")

    def query(self, sentence_vec: torch.Tensor, event_type: str, k: int = 3) -> list:
        """
        Return top-K triples that involve event_type, ranked by
        cosine similarity to sentence_vec.

        Args:
            sentence_vec: tensor(hidden,) — typically the CLS vector of the sentence
            event_type:   e.g. "Conflict.Attack"
            k:            number of triples to return

        Returns:
            list of [head, relation, tail] lists (up to k)
        """
        # Filter to triples that mention this event type
        candidate_indices = [
            i for i, key in enumerate(self.triple_keys)
            if key[0] == event_type or key[2] == event_type
        ]
        if not candidate_indices:
            return []

        cand_vecs = self.vec_matrix[candidate_indices]  # (M, hidden)
        query_vec = sentence_vec.unsqueeze(0)           # (1, hidden)

        sims = F.cosine_similarity(query_vec, cand_vecs, dim=1)  # (M,)
        topk = min(k, len(candidate_indices))
        top_idx = torch.topk(sims, topk).indices.tolist()

        return [list(self.triple_keys[candidate_indices[i]]) for i in top_idx]

    @classmethod
    def from_file(cls, triples_path: str, encoder):
        with open(triples_path, encoding="utf-8") as f:
            triples = json.load(f)
        return cls(triples, encoder)
