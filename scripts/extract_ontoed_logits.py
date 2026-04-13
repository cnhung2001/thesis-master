"""
Run OntoED evaluation and save full logits (top-N per instance) to a JSON file.

Usage:
    cd D:/Reasoning_In_EE
    python scripts/extract_ontoed_logits.py [--top-n 10]

Output:
    data/ontoed_logits.json  — list of {"gold": int, "top_n": [idx,...], "scores": [float,...]}
"""
import argparse
import json
import os
import sys

# Run from OntoED directory so its imports work
ONTOED_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "OntoED")
sys.path.insert(0, ONTOED_DIR)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import codecs
import numpy as np
import torch
from torch.utils.data import DataLoader, SequentialSampler, TensorDataset
from transformers import BertTokenizer
import config

# Import OntoED model classes
from ontoed import OntoED as BertForOntoED
from data_utils import OntoEventProcessor, convert_examples_to_features, processors

CHECKPOINT_DIR = config.ENCODER_MODEL          # OntoED/history_model
DATA_DIR       = config.ONTOEVENT_DIR
OUTPUT_PATH    = os.path.join(config.DATA_DIR, "ontoed_logits.json")


def load_model_and_tokenizer():
    tokenizer = BertTokenizer.from_pretrained(CHECKPOINT_DIR, do_lower_case=True)
    model = BertForOntoED.from_pretrained(CHECKPOINT_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return model, tokenizer, device


def get_label_list():
    with codecs.open(os.path.join(DATA_DIR, "event_dict_test_data.json"), "r", "utf-8") as f:
        data = json.loads(f.read())
    return list(data.keys())


def load_test_features(tokenizer, label_list, max_seq_length=128):
    cache_file = os.path.join(
        DATA_DIR, f"Cached_test_bert-base-uncased_{max_seq_length}_ontoevent"
    )
    if os.path.exists(cache_file):
        print(f"Loading cached test features from {cache_file}")
        features = torch.load(cache_file)
    else:
        processor = OntoEventProcessor()
        examples = processor.get_test_examples(DATA_DIR)
        features = convert_examples_to_features(
            examples, label_list, max_seq_length, tokenizer
        )
        torch.save(features, cache_file)
    return features


def features_to_dataset(features):
    all_input_ids   = torch.tensor([f.input_ids   for f in features], dtype=torch.long)
    all_input_mask  = torch.tensor([f.input_mask  for f in features], dtype=torch.long)
    all_segment_ids = torch.tensor([f.segment_ids for f in features], dtype=torch.long)
    all_label_ids   = torch.tensor([f.label       for f in features], dtype=torch.long)
    all_example_ids = torch.tensor([f.example_id  for f in features], dtype=torch.long)
    all_rel_example_ids = torch.stack([f.rel_example_ids for f in features])
    all_rel_label_ids   = torch.stack([f.rel_label_ids   for f in features])
    return TensorDataset(all_input_ids, all_input_mask, all_segment_ids,
                         all_label_ids, all_example_ids,
                         all_rel_example_ids, all_rel_label_ids)


def run(top_n=10):
    print("Loading model and tokenizer...")
    model, tokenizer, device = load_model_and_tokenizer()

    label_list = get_label_list()
    print(f"Labels: {len(label_list)}")

    print("Loading test features...")
    features = load_test_features(tokenizer, label_list)
    dataset  = features_to_dataset(features)

    loader = DataLoader(dataset, sampler=SequentialSampler(dataset), batch_size=16)

    all_logits = []
    all_golds  = []

    print(f"Running evaluation on {len(features)} instances...")
    for batch in loader:
        batch = tuple(t.to(device) for t in batch)
        with torch.no_grad():
            inputs = {
                "input_ids":      batch[0],
                "attention_mask": batch[1],
                "token_type_ids": batch[2],
                "labels":         None,        # inductive — no gold labels at test
                "example_ids":    batch[4],
                "rel_example_ids":batch[5],
                "rel_label_ids":  batch[6],
            }
            outputs = model(**inputs)
            logits  = outputs[0]   # [batch, num_labels] — no loss prepended when labels=None

        all_logits.append(logits.cpu().float().numpy())
        all_golds.extend(batch[3].cpu().numpy().tolist())

    all_logits = np.concatenate(all_logits, axis=0)   # [N, 100]
    all_golds  = np.array(all_golds)

    # Compute accuracy
    preds_top1 = np.argmax(all_logits, axis=1)
    acc = (preds_top1 == all_golds).mean()
    print(f"Top-1 accuracy: {acc*100:.2f}%")

    # Build output — include doc_id/sent_id for index-free matching
    # Features were generated from processor.get_test_examples() which
    # iterates event_dict_test_data.json in insertion order
    import codecs as _codecs
    with _codecs.open(os.path.join(DATA_DIR, "event_dict_test_data.json"), "r", "utf-8") as _f:
        raw_test = json.loads(_f.read())
    flat_test = []
    for etype, items in raw_test.items():
        for item in items:
            flat_test.append(item)

    results = []
    for i in range(len(all_golds)):
        row_logits = all_logits[i]
        top_idx    = np.argsort(-row_logits)[:top_n].tolist()
        item = flat_test[i] if i < len(flat_test) else {}
        gold_type = label_list[int(all_golds[i])]
        results.append({
            "doc_id":   item.get("doc_id", ""),
            "sent_id":  str(item.get("sent_id", "")),
            "gold":     int(all_golds[i]),
            "gold_type": gold_type,
            "key": f"{gold_type}||{item.get('doc_id','')}||{item.get('sent_id','')}",
            "top_n_idx": top_idx,
            "top_n_types": [label_list[j] for j in top_idx],
            "top_n_scores": [float(row_logits[j]) for j in top_idx],
        })

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Saved logits for {len(results)} instances -> {OUTPUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-n", type=int, default=10)
    args = parser.parse_args()
    run(args.top_n)
