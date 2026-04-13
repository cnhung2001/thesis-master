"""
Few-shot evaluation with OntoED + LLM Re-ranking pipeline (v5).

For each ratio in [1%, 5%, 10%, 15%, 20%] and multiple seeds:
  1. Sample X% of training data
  2. Rebuild OntoED prototype embeddings from the sample
  3. Run OntoED inference on full test set (no gold labels — pure inference)
  4. Apply LLM re-ranking with confidence-gated routing (v5 logic)

Ratios: config.FEWSHOT_RATIOS
Seeds:  config.FEWSHOT_SEEDS (default 5)

Usage:
    python experiments/run_fewshot_llm.py [--seeds 1] [--small] [--ratios 0.01,0.05]
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ONTOED_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "OntoED")
sys.path.insert(0, ONTOED_DIR)

import codecs
import numpy as np
import torch
from torch.utils.data import DataLoader, SequentialSampler
from transformers import BertTokenizer

import config
from src.utils import load_instances, set_seed, compute_metrics, sample_fewshot
from src.encoder import InstanceEncoder
from src.ontology_query import AdaptiveOntologyQuery
from src.verbalizer import TemplateVerbalizer, OpenAIVerbalizer, CachedVerbalizer
from src.prompt_builder import PromptBuilder
from src.scorer import OpenAIListwiseScorer
from src.predictor import _sanitize

# OntoED imports
from ontoed import OntoED
from data_utils import OntoEventProcessor, convert_examples_to_features


def p(*a, **kw):
    kw.setdefault("flush", True)
    print(*a, **kw)


CONFIDENCE_THRESHOLD = 1.0   # gap [0,1): OntoED acc=48% → use LLM
                              # gap [1,2): OntoED acc=60% → trust OntoED (LLM hurts here)
LLM_TOP_N = 5


def get_label_list():
    with codecs.open(
        os.path.join(config.ONTOEVENT_DIR, "event_dict_test_data.json"), "r", "utf-8"
    ) as f:
        data = json.loads(f.read())
    return list(data.keys())


def load_test_features(tokenizer, label_list, max_seq_length=128):
    cache_file = os.path.join(
        config.ONTOEVENT_DIR,
        f"Cached_test_bert-base-uncased_{max_seq_length}_ontoevent",
    )
    if os.path.exists(cache_file):
        return torch.load(cache_file, map_location="cpu")
    processor = OntoEventProcessor()
    examples = processor.get_test_examples(config.ONTOEVENT_DIR)
    features = convert_examples_to_features(examples, label_list, max_seq_length, tokenizer)
    torch.save(features, cache_file)
    return features


def features_to_tensor(features):
    return (
        torch.tensor([f.input_ids   for f in features], dtype=torch.long),
        torch.tensor([f.input_mask  for f in features], dtype=torch.long),
        torch.tensor([f.segment_ids for f in features], dtype=torch.long),
        torch.tensor([f.label       for f in features], dtype=torch.long),
        torch.tensor([f.example_id  for f in features], dtype=torch.long),
        torch.stack([f.rel_example_ids for f in features]),
        torch.stack([f.rel_label_ids   for f in features]),
    )


def rebuild_prototypes_from_fewshot(model, tokenizer, train_sample, label_list, device, max_seq_length=128):
    """
    Rebuild OntoED prototype embeddings from a few-shot training sample.
    Replaces model.proto.prototypes.weight in-place.
    """
    from data_utils import convert_examples_to_features
    from torch.utils.data import TensorDataset

    label2id = {l: i for i, l in enumerate(label_list)}

    # Build training features for few-shot sample
    from data_utils import InputExample
    examples = []
    for inst in train_sample:
        tp = inst["trigger_pos"]
        tL = tp[0] if isinstance(tp, list) else int(tp)
        tR = tp[1] if isinstance(tp, list) else tL
        examples.append(InputExample(
            example_id=f"{inst['event_type']}-{inst['doc_id']}-{inst['sent_id']}",
            tokens=inst["event_mention_tokens"],
            triggerL=tL, triggerR=tR,
            label=inst["event_type"],
        ))

    _prev_dir = os.getcwd()
    os.chdir(ONTOED_DIR)
    features = convert_examples_to_features(examples, label_list, max_seq_length, tokenizer)
    os.chdir(_prev_dir)

    all_ids   = torch.tensor([f.input_ids   for f in features], dtype=torch.long).to(device)
    all_mask  = torch.tensor([f.input_mask  for f in features], dtype=torch.long).to(device)
    all_seg   = torch.tensor([f.segment_ids for f in features], dtype=torch.long).to(device)
    all_label = torch.tensor([f.label       for f in features], dtype=torch.long).to(device)

    # Collect instance embeddings grouped by label
    model.eval()
    vecs_by_label = {i: [] for i in range(len(label_list))}
    batch_size = 32

    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            b_ids  = all_ids[start:start+batch_size]
            b_mask = all_mask[start:start+batch_size]
            b_seg  = all_seg[start:start+batch_size]
            b_lbl  = all_label[start:start+batch_size]

            outputs = model.bert(
                input_ids=b_ids,
                attention_mask=b_mask,
                token_type_ids=b_seg,
            )
            seq_out = outputs[0]
            bs = seq_out.size(0)
            pooled = model.maxpooling(seq_out.transpose(1, 2)).contiguous().view(bs, model.config.hidden_size)
            pooled = torch.nn.functional.relu(pooled)  # [bs, H]

            for i, lbl in enumerate(b_lbl.cpu().tolist()):
                vecs_by_label[lbl].append(pooled[i].cpu())

    # Compute mean per label and set prototype weights
    proto_weight = model.proto.prototypes.weight.data.clone()
    for lbl, vecs in vecs_by_label.items():
        if vecs:
            proto_weight[lbl] = torch.stack(vecs).mean(dim=0).to(device)
    model.proto.prototypes.weight.data.copy_(proto_weight)


def extract_logits_pure(model, test_features, device, batch_size=16):
    """Run OntoED inference WITHOUT gold labels. Returns logits [N, 100]."""
    tensors   = features_to_tensor(test_features)
    from torch.utils.data import TensorDataset
    dataset   = TensorDataset(*tensors)
    loader    = DataLoader(dataset, sampler=SequentialSampler(dataset), batch_size=batch_size)

    all_logits = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = tuple(t.to(device) for t in batch)
            outputs = model(
                input_ids=batch[0], attention_mask=batch[1],
                token_type_ids=batch[2],
                labels=None,                   # pure inference — no gold label
                example_ids=batch[4],
                rel_example_ids=batch[5],
                rel_label_ids=batch[6],
            )
            all_logits.append(outputs[0].cpu().float().numpy())
    return np.concatenate(all_logits, axis=0)   # [N, 100]


def run_single(ratio, seed, model, tokenizer, label_list, test_features,
               test_instances, device, onto_query, verbalizer, builder, scorer,
               small=False, no_llm=False):
    """One (ratio, seed) run. Returns metrics dict."""
    set_seed(seed)
    train_all = load_instances(os.path.join(config.PROCESSED_DIR, "train.json"))
    train_sample = sample_fewshot(train_all, ratio, seed)
    p(f"    ratio={ratio:.0%}  seed={seed}  train_n={len(train_sample):,}", end="  ")

    # Rebuild prototypes from few-shot sample
    rebuild_prototypes_from_fewshot(model, tokenizer, train_sample, label_list, device)

    # Extract logits (pure inference, no gold labels)
    logits = extract_logits_pure(model, test_features, device)   # [N, 100]

    # Use small subset if requested
    if small:
        small_instances = load_instances(os.path.join(config.PROCESSED_DIR, "test_small.json"))
        # Build index mapping for small set
        full_lookup = {}
        for raw_idx, inst in enumerate(test_instances):
            key = f"{inst['event_type']}||{inst.get('doc_id','')}||{inst.get('sent_id','')}"
            full_lookup[key] = raw_idx
        eval_instances = small_instances
        def get_logit_idx(inst):
            key = f"{inst['event_type']}||{inst.get('doc_id','')}||{inst.get('sent_id','')}"
            return full_lookup.get(key, None)
    else:
        eval_instances = test_instances
        def get_logit_idx(inst):
            return test_instances.index(inst) if inst in test_instances else None

    # Build fast lookup: (event_type, doc_id, sent_id) -> logit row index
    key_to_idx = {}
    for i, inst in enumerate(test_instances):
        k = f"{inst['event_type']}||{inst.get('doc_id','')}||{inst.get('sent_id','')}"
        key_to_idx[k] = i

    preds, golds = [], []
    encoder = InstanceEncoder(config.ENCODER_MODEL, config.MAX_SEQ_LENGTH)

    for inst in eval_instances:
        k      = f"{inst['event_type']}||{inst.get('doc_id','')}||{inst.get('sent_id','')}"
        li     = key_to_idx.get(k)
        gold   = inst["event_type"]

        if li is None:
            preds.append(label_list[0])
            golds.append(gold)
            continue

        row_logits = logits[li]
        top_idx    = np.argsort(-row_logits)[:10].tolist()
        candidates = [label_list[j] for j in top_idx]
        scores_od  = [float(row_logits[j]) for j in top_idx]
        gap        = scores_od[0] - scores_od[1] if len(scores_od) > 1 else 999

        ontoed_pred  = candidates[0]

        top2_same_parent = (
            len(candidates) >= 2 and
            candidates[0].split(".")[0] == candidates[1].split(".")[0]
        )
        use_llm = not no_llm and (gap < CONFIDENCE_THRESHOLD) and top2_same_parent

        if not use_llm:
            predicted = ontoed_pred
        else:
            sentence = _sanitize(inst["event_mention"])
            trigger  = _sanitize(inst["trigger"])
            enc      = encoder.encode(sentence, inst["trigger_pos_start"])
            llm_cands = candidates[:LLM_TOP_N]
            verbalized = {}
            for et in llm_cands:
                triples = onto_query.query(enc["cls_vec"], et, k=config.K_TRIPLES)
                verbalized[et] = [verbalizer.verbalize(h, r, t, sentence) for h, r, t in triples]
            scores_llm = scorer.rank(
                sentence=sentence, trigger=trigger,
                candidates=llm_cands, definitions=builder.definitions,
                verbalized_per_candidate=verbalized,
                gap=gap,
            )
            predicted = max(scores_llm, key=scores_llm.get) if scores_llm else ontoed_pred

        preds.append(predicted)
        golds.append(gold)

    m = compute_metrics(golds, preds)
    p(f"micro_f1={m['micro_f1']*100:.2f}%  macro_f1={m['macro_f1']*100:.2f}%")
    return m


def run(n_seeds=None, small=False, out_dir=None, ratios_override=None, no_llm=False):
    out_dir = out_dir or os.path.join(config.RESULTS_DIR, "fewshot_llm")
    os.makedirs(out_dir, exist_ok=True)

    label_list = get_label_list()
    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ratios     = ratios_override or config.FEWSHOT_RATIOS
    seeds      = config.FEWSHOT_SEEDS[:n_seeds] if n_seeds else config.FEWSHOT_SEEDS

    p(f"\n{'='*72}")
    mode = "OntoED only (no LLM)" if no_llm else "OntoED + LLM"
    p(f"Few-shot [{mode}]  |  ratios={[f'{r:.0%}' for r in ratios]}  seeds={seeds}")
    p(f"Model: {config.ENCODER_MODEL}")
    p(f"{'='*72}\n")

    p("Loading OntoED model and tokenizer...")
    tokenizer = BertTokenizer.from_pretrained(config.ENCODER_MODEL, do_lower_case=True)
    model     = OntoED.from_pretrained(config.ENCODER_MODEL).to(device)

    p("Loading test features...")
    test_features  = load_test_features(tokenizer, label_list)
    test_instances = load_instances(os.path.join(config.PROCESSED_DIR, "test.json"))

    p("Loading LLM components...")
    encoder    = InstanceEncoder(config.ENCODER_MODEL, config.MAX_SEQ_LENGTH)
    onto_query = AdaptiveOntologyQuery.from_file(config.TRIPLES_PATH, encoder)
    verbalizer = CachedVerbalizer(OpenAIVerbalizer(config.OPENAI_MODEL), config.VERBALIZE_CACHE)
    builder    = PromptBuilder.from_file(config.DEFINITIONS_PATH)
    scorer     = OpenAIListwiseScorer(config.OPENAI_MODEL)

    all_results = {}

    for ratio in ratios:
        key = f"{ratio:.0%}"
        all_results[key] = []
        p(f"\n--- Ratio {key} ---")
        for seed in seeds:
            m = run_single(ratio, seed, model, tokenizer, label_list,
                           test_features, test_instances, device,
                           onto_query, verbalizer, builder, scorer, small=small, no_llm=no_llm)
            all_results[key].append({
                "seed": seed,
                "micro_f1": m["micro_f1"],
                "macro_f1": m["macro_f1"],
            })

    # Summary table
    p(f"\n{'='*72}")
    p(f"{'Ratio':>6}  {'micro mean':>11}  {'micro std':>10}  {'macro mean':>11}")
    p("-" * 48)
    summary = {}
    for key, runs in all_results.items():
        micro = [r["micro_f1"] * 100 for r in runs]
        macro = [r["macro_f1"] * 100 for r in runs]
        mu_mi = statistics.mean(micro)
        sd_mi = statistics.stdev(micro) if len(micro) > 1 else 0.0
        mu_ma = statistics.mean(macro)
        p(f"  {key:>5}   {mu_mi:>9.2f}%  {sd_mi:>8.2f}%  {mu_ma:>9.2f}%")
        summary[key] = {"micro_mean": mu_mi, "micro_std": sd_mi, "macro_mean": mu_ma, "runs": runs}
    p(f"{'='*72}")

    fname = "fewshot_ontoed_results.json" if no_llm else "fewshot_llm_results.json"
    out = os.path.join(out_dir, fname)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    p(f"Saved -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds",   type=int, default=None)
    parser.add_argument("--small",   action="store_true")
    parser.add_argument("--ratios",  default=None,
                        help="Comma-separated ratios, e.g. 0.01,0.05")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--no-llm", action="store_true",
                        help="OntoED only (no LLM re-ranking) — use as inductive baseline")
    args = parser.parse_args()
    ratios = [float(r) for r in args.ratios.split(",")] if args.ratios else None
    run(args.seeds, args.small, args.out_dir, ratios, no_llm=args.no_llm)
