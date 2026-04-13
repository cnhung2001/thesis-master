"""
Few-shot evaluation matching the paper's protocol (Table 5).

Protocol (identical to paper):
  - 80/10/10 TYPE split (80 seen / 10 val / 10 unseen), seed=42
  - For each ratio X% in [1%, 5%, 10%, 15%, 20%]:
      * Sample X% of training instances from 80 SEEN types
      * Rebuild OntoED prototype embeddings from that sample
      * Test on instances from 10 UNSEEN types ONLY
  - Two modes per run:
      * --no-llm  : OntoED top-1 only (inductive baseline)
      * (default) : OntoED + LLM re-ranking (our pipeline)

For unseen type instances, the confidence gap is always low (prototypes
were NOT trained on those types), so LLM is called for ~100% of cases.
LLM re-ranks among the 10 unseen type candidates using ontology context.

Comparison targets (paper Table 5 micro-F1):
  OntoED paper: 1%=44.98, 5%=52.19, 10%=58.53, 15%=62.47, 20%=65.51

Usage:
    python experiments/run_fewshot_paper.py
    python experiments/run_fewshot_paper.py --no-llm   # baseline only
    python experiments/run_fewshot_paper.py --seeds 1 --ratios 0.01,0.05
"""
import argparse
import codecs
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ONTOED_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "OntoED")
sys.path.insert(0, ONTOED_DIR)

import numpy as np
import torch
from torch.utils.data import DataLoader, SequentialSampler, TensorDataset
from transformers import BertTokenizer

import config
from src.utils import load_instances, set_seed, compute_metrics, sample_fewshot
from src.encoder import InstanceEncoder
from src.ontology_query import AdaptiveOntologyQuery
from src.verbalizer import OpenAIVerbalizer, CachedVerbalizer
from src.prompt_builder import PromptBuilder
from src.scorer import OpenAIListwiseScorer
from src.predictor import _sanitize

from ontoed import OntoED
from data_utils import OntoEventProcessor, convert_examples_to_features, InputExample

CONFIDENCE_THRESHOLD = 2.0
LLM_TOP_N = 5


def p(*a, **kw):
    kw.setdefault("flush", True)
    print(*a, **kw)


def get_type_split():
    """80 seen / 10 val / 10 unseen, seed=42 — identical to run_zeroshot_llm.py."""
    with codecs.open(config.RAW_TEST, "r", "utf-8") as f:
        data = json.load(f)
    all_types = sorted(data.keys())
    rng = random.Random(config.ZEROSHOT_SEED)
    shuffled = all_types[:]
    rng.shuffle(shuffled)
    seen   = set(shuffled[:config.ZEROSHOT_TRAIN_N])
    val    = set(shuffled[config.ZEROSHOT_TRAIN_N:config.ZEROSHOT_TRAIN_N + config.ZEROSHOT_VAL_N])
    unseen = set(shuffled[config.ZEROSHOT_TRAIN_N + config.ZEROSHOT_VAL_N:])
    return seen, val, unseen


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
    examples  = processor.get_test_examples(config.ONTOEVENT_DIR)
    features  = convert_examples_to_features(examples, label_list, max_seq_length, tokenizer)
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


def rebuild_prototypes(model, tokenizer, train_sample, label_list, device, max_seq_length=128):
    """Rebuild prototype embeddings from few-shot sample (seen types only)."""
    label2id = {l: i for i, l in enumerate(label_list)}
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

    _prev = os.getcwd()
    os.chdir(ONTOED_DIR)
    features = convert_examples_to_features(examples, label_list, max_seq_length, tokenizer)
    os.chdir(_prev)

    all_ids   = torch.tensor([f.input_ids   for f in features], dtype=torch.long).to(device)
    all_mask  = torch.tensor([f.input_mask  for f in features], dtype=torch.long).to(device)
    all_seg   = torch.tensor([f.segment_ids for f in features], dtype=torch.long).to(device)
    all_label = torch.tensor([f.label       for f in features], dtype=torch.long).to(device)

    model.eval()
    vecs_by_label = {i: [] for i in range(len(label_list))}
    with torch.no_grad():
        for start in range(0, len(features), 32):
            b_ids  = all_ids[start:start+32]
            b_mask = all_mask[start:start+32]
            b_seg  = all_seg[start:start+32]
            b_lbl  = all_label[start:start+32]
            seq_out = model.bert(input_ids=b_ids, attention_mask=b_mask, token_type_ids=b_seg)[0]
            bs = seq_out.size(0)
            pooled = model.maxpooling(seq_out.transpose(1, 2)).contiguous().view(bs, model.config.hidden_size)
            pooled = torch.nn.functional.relu(pooled)
            for i, lbl in enumerate(b_lbl.cpu().tolist()):
                vecs_by_label[lbl].append(pooled[i].cpu())

    proto_weight = model.proto.prototypes.weight.data.clone()
    for lbl, vecs in vecs_by_label.items():
        if vecs:
            proto_weight[lbl] = torch.stack(vecs).mean(dim=0).to(device)
    model.proto.prototypes.weight.data.copy_(proto_weight)


def extract_logits(model, test_features, device, batch_size=16):
    """Pure inductive inference (labels=None). Returns logits [N, 100]."""
    dataset = TensorDataset(*features_to_tensor(test_features))
    loader  = DataLoader(dataset, sampler=SequentialSampler(dataset), batch_size=batch_size)
    all_logits = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = tuple(t.to(device) for t in batch)
            outputs = model(
                input_ids=batch[0], attention_mask=batch[1],
                token_type_ids=batch[2], labels=None,
                example_ids=batch[4], rel_example_ids=batch[5], rel_label_ids=batch[6],
            )
            all_logits.append(outputs[0].cpu().float().numpy())
    return np.concatenate(all_logits, axis=0)


def run_single(ratio, seed, model, tokenizer, label_list, test_features,
               all_test_instances, unseen_list, device,
               encoder, onto_query, verbalizer, builder, scorer,
               no_llm=False):
    """One (ratio, seed) run on unseen-type test instances only."""
    set_seed(seed)

    # Sample X% from SEEN types only
    train_all    = load_instances(os.path.join(config.PROCESSED_DIR, "train.json"))
    seen_types   = set(label_list) - set(unseen_list)
    train_seen   = [inst for inst in train_all if inst["event_type"] in seen_types]
    train_sample = sample_fewshot(train_seen, ratio, seed)
    p(f"    ratio={ratio:.0%}  seed={seed}  seen_train_n={len(train_sample):,}", end="  ")

    # Rebuild prototypes from seen types only
    rebuild_prototypes(model, tokenizer, train_sample, label_list, device)

    # Extract inductive logits for all test instances
    logits = extract_logits(model, test_features, device)

    # Build index: key → row index in logits / all_test_instances
    key_to_idx = {}
    for i, inst in enumerate(all_test_instances):
        k = f"{inst['event_type']}||{inst.get('doc_id','')}||{inst.get('sent_id','')}"
        key_to_idx[k] = i

    # Evaluate on UNSEEN type instances only
    test_unseen = [inst for inst in all_test_instances if inst["event_type"] in set(unseen_list)]

    preds, golds = [], []
    for inst in test_unseen:
        k  = f"{inst['event_type']}||{inst.get('doc_id','')}||{inst.get('sent_id','')}"
        li = key_to_idx.get(k)
        gold = inst["event_type"]

        if li is None:
            preds.append(unseen_list[0])
            golds.append(gold)
            continue

        row_logits = logits[li]
        top_idx    = np.argsort(-row_logits)[:10].tolist()
        scores_od  = [float(row_logits[j]) for j in top_idx]
        gap        = scores_od[0] - scores_od[1] if len(scores_od) > 1 else 999
        ontoed_pred = label_list[top_idx[0]]

        if no_llm or gap >= CONFIDENCE_THRESHOLD:
            predicted = ontoed_pred
        else:
            sentence = _sanitize(inst["event_mention"])
            trigger  = _sanitize(inst["trigger"])
            enc      = encoder.encode(sentence, inst["trigger_pos_start"])
            verbalized = {}
            for et in unseen_list:
                triples = onto_query.query(enc["cls_vec"], et, k=config.K_TRIPLES)
                verbalized[et] = [verbalizer.verbalize(h, r, t, sentence) for h, r, t in triples]
            scores_llm = scorer.rank(
                sentence=sentence, trigger=trigger,
                candidates=unseen_list,
                definitions=builder.definitions,
                verbalized_per_candidate=verbalized,
            )
            predicted = max(scores_llm, key=scores_llm.get) if scores_llm else ontoed_pred

        preds.append(predicted)
        golds.append(gold)

    m = compute_metrics(golds, preds)
    p(f"micro_f1={m['micro_f1']*100:.2f}%  macro_f1={m['macro_f1']*100:.2f}%")
    return m


def run(n_seeds=None, out_dir=None, ratios_override=None, no_llm=False):
    out_dir = out_dir or os.path.join(config.RESULTS_DIR, "fewshot_paper")
    os.makedirs(out_dir, exist_ok=True)

    seen_types, val_types, unseen_types = get_type_split()
    unseen_list = sorted(unseen_types)
    label_list  = get_label_list()
    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ratios      = ratios_override or config.FEWSHOT_RATIOS
    seeds       = config.FEWSHOT_SEEDS[:n_seeds] if n_seeds else config.FEWSHOT_SEEDS

    p(f"\n{'='*72}")
    mode = "OntoED only (inductive baseline)" if no_llm else "OntoED + LLM (paper protocol)"
    p(f"Few-shot [{mode}]")
    p(f"Seen types: {len(seen_types)}  |  Unseen test types: {len(unseen_types)}")
    p(f"Unseen: {unseen_list}")
    p(f"Ratios: {[f'{r:.0%}' for r in ratios]}  Seeds: {seeds}")
    p(f"{'='*72}\n")

    p("Loading OntoED model...")
    tokenizer = BertTokenizer.from_pretrained(config.ENCODER_MODEL, do_lower_case=True)
    model     = OntoED.from_pretrained(config.ENCODER_MODEL).to(device)

    p("Loading test features...")
    test_features    = load_test_features(tokenizer, label_list)
    all_test_instances = load_instances(os.path.join(config.PROCESSED_DIR, "test.json"))

    encoder    = InstanceEncoder(config.ENCODER_MODEL, config.MAX_SEQ_LENGTH)
    onto_query = AdaptiveOntologyQuery.from_file(config.TRIPLES_PATH, encoder)
    verbalizer = CachedVerbalizer(OpenAIVerbalizer(config.OPENAI_MODEL), config.VERBALIZE_CACHE)
    builder    = PromptBuilder.from_file(config.DEFINITIONS_PATH)
    scorer     = OpenAIListwiseScorer(config.OPENAI_MODEL)

    # Paper baseline (Table 5)
    paper_baseline = {
        "1%": 44.98, "5%": 52.19, "10%": 58.53, "15%": 62.47, "20%": 65.51
    }

    all_results = {}
    for ratio in ratios:
        key = f"{ratio:.0%}"
        all_results[key] = []
        p(f"\n--- Ratio {key} ---")
        for seed in seeds:
            m = run_single(ratio, seed, model, tokenizer, label_list,
                           test_features, all_test_instances, unseen_list, device,
                           encoder, onto_query, verbalizer, builder, scorer,
                           no_llm=no_llm)
            all_results[key].append({
                "seed": seed, "micro_f1": m["micro_f1"], "macro_f1": m["macro_f1"],
            })

    # Summary
    p(f"\n{'='*72}")
    p(f"{'Ratio':>6}  {'micro mean':>11}  {'micro std':>9}  {'macro mean':>11}  {'paper OntoED':>13}")
    p("-" * 60)
    summary = {}
    for key, runs in all_results.items():
        micro = [r["micro_f1"] * 100 for r in runs]
        macro = [r["macro_f1"] * 100 for r in runs]
        mu_mi = statistics.mean(micro)
        sd_mi = statistics.stdev(micro) if len(micro) > 1 else 0.0
        mu_ma = statistics.mean(macro)
        paper = paper_baseline.get(key, "—")
        p(f"  {key:>5}   {mu_mi:>9.2f}%  {sd_mi:>7.2f}%  {mu_ma:>9.2f}%  {paper:>12}")
        summary[key] = {
            "micro_mean": mu_mi, "micro_std": sd_mi, "macro_mean": mu_ma,
            "paper_ontoed_micro": paper_baseline.get(key),
            "runs": runs,
        }
    p(f"{'='*72}")

    fname = "fewshot_baseline_results.json" if no_llm else "fewshot_pipeline_results.json"
    out = os.path.join(out_dir, fname)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    p(f"Saved -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds",   type=int, default=None)
    parser.add_argument("--ratios",  default=None, help="e.g. 0.01,0.05")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--no-llm",  action="store_true",
                        help="OntoED inductive baseline (no LLM)")
    args = parser.parse_args()
    ratios = [float(r) for r in args.ratios.split(",")] if args.ratios else None
    run(args.seeds, args.out_dir, ratios, no_llm=args.no_llm)
