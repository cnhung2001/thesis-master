# SPEC — Ontology-driven Prompt Generation for Event Detection
## Tài liệu kỹ thuật xuyên suốt nghiên cứu

**Học viên:** Cao Nguyễn Hùng  
**Phiên bản:** 1.0 — Tháng 3/2026  
**Ngôn ngữ thực nghiệm chính:** Tiếng Anh (OntoEvent)  
**Mở rộng tùy chọn:** Tiếng Việt (nếu còn thời gian)

---

## Mục lục

1. [Tổng quan bài toán](#1-tổng-quan-bài-toán)
2. [Định nghĩa chính thức](#2-định-nghĩa-chính-thức)
3. [Kiến trúc hệ thống](#3-kiến-trúc-hệ-thống)
4. [Module 1 — Instance Encoder](#4-module-1--instance-encoder)
5. [Module 2 — Adaptive Ontology Query](#5-module-2--adaptive-ontology-query)
6. [Module 3 — LLM Verbalizer](#6-module-3--llm-verbalizer)
7. [Module 4 — Prompt Builder](#7-module-4--prompt-builder)
8. [Module 5 — Scoring & Prediction](#8-module-5--scoring--prediction)
9. [Dataset & Experimental Setup](#9-dataset--experimental-setup)
10. [Baselines cần so sánh](#10-baselines-cần-so-sánh)
11. [Evaluation Protocol](#11-evaluation-protocol)
12. [Ablation Study Plan](#12-ablation-study-plan)
13. [Kế hoạch implement theo tuần](#13-kế-hoạch-implement-theo-tuần)
14. [Cấu trúc thư mục dự án](#14-cấu-trúc-thư-mục-dự-án)
15. [Checklist trước khi bảo vệ](#15-checklist-trước-khi-bảo-vệ)

---

## 1. Tổng quan bài toán

### 1.1 Bài toán Event Detection (ED)

**Input:** Câu văn tiếng Anh có chứa trigger word, đã biết vị trí trigger.  
**Output:** Trigger word đó thuộc event type nào trong tập 100 loại của OntoEvent.

**Ví dụ minh họa:**
```
Input:  "Former NOPD officer David Warren shot and killed Henry Glover."
Trigger: "killed" (vị trí 7)
Output: event_type = "Killing"

Input:  "David was convicted and sentenced to 25 years in prison."
Trigger: "convicted" (vị trí 3)
Output: event_type = "Convict"
```

### 1.2 Hai thách thức cốt lõi

**Thách thức 1 — Data imbalance nghiêm trọng:**

Dataset OntoEvent có 100 event type với phân phối rất lệch:
- `Marry`: 26.229 instances — model học tốt
- `Pardon`: 10 instances — model gần như không học được
- `Extradition`: 14 instances — tương tự

Model thuần dữ liệu bị overfitting trên class phổ biến và fail hoàn toàn với class hiếm.

**Thách thức 2 — Zero-shot generalization:**

Trong thực tế, event type mới liên tục xuất hiện. Model cần nhận diện được event type hoàn toàn mới mà không cần train lại từ đầu.

### 1.3 Tại sao Ontology là chìa khóa

Ontology cung cấp tri thức có cấu trúc về **quan hệ giữa các event type** — hoàn toàn độc lập với số lượng training instance.

Ngay cả khi `Pardon` chỉ có 10 ví dụ, ontology vẫn biết:
- `Pardon` thuộc supertype `Justice`
- `(Acquit, BEFORE, Pardon)` — Tha bổng thường xảy ra trước Ân xá
- `(Sentence, BEFORE, Pardon)` — Kết án thường xảy ra trước Ân xá

Tri thức này không thể rút ra từ 10 ví dụ nhưng ontology có sẵn và đáng tin cậy.

### 1.4 Novelty — ba điểm then chốt

| Điểm | Cách cũ | Đề tài này |
|---|---|---|
| Nguồn tri thức | Chỉ học từ data | Kết hợp data + ontology |
| Verbalization | Template cứng hoặc không có | **LLM Verbalizer context-aware** |
| Triple selection | Lấy tất cả triple liên quan | **Adaptive — chọn top-K relevant nhất** |

> **Core claim:** LLM Verbalizer context-aware tốt hơn template cứng vì nó tạo ra mô tả phù hợp với ngữ cảnh câu văn cụ thể, giúp LLM scoring hiểu đúng hơn.

---

## 2. Định nghĩa chính thức

### 2.1 Ký hiệu

| Ký hiệu | Ý nghĩa |
|---|---|
| `S = {w_1, ..., w_L}` | Câu văn đầu vào, L token |
| `w_t` | Trigger word tại vị trí t |
| `E = {e_1, ..., e_N}` | Tập N event type (N=100 trong OntoEvent) |
| `O` | Event ontology — đồ thị tri thức |
| `R` | Tập quan hệ: {BEFORE, AFTER, CAUSE, CAUSEDBY, SUBSUPER, SUPERSUB, COSUPER, EQUAL} |
| `τ = (e_h, r, e_t)` | Một triple trong ontology |
| `T_k(e, S)` | Top-K triple liên quan nhất đến e VÀ câu văn S |
| `v(τ, S)` | Verbalized description của triple τ trong context S |
| `score(e, S)` | Điểm phù hợp của e với câu S, range [0, 1] |

### 2.2 Phát biểu bài toán

**Tìm:** `e* = argmax_{e ∈ C(S)} score(e, S)`

Trong đó:
- `C(S)` = top-10 candidate event types (lọc bằng prototype similarity)
- `score(e, S) = LLM(Prompt(S, e, T_k(e,S)))`

---

## 3. Kiến trúc hệ thống

### 3.1 Sơ đồ tổng quát

```
INPUT: Sentence S + Trigger position t
          │
          ▼
┌─────────────────────┐
│   MODULE 1          │
│   Instance Encoder  │  → cls_vec (768d), trigger_vec (768d)
│   (RoBERTa-base)    │
└──────────┬──────────┘
           │
     ┌─────┴──────┐
     │            │
     ▼            ▼
┌──────────┐  ┌─────────────────────┐
│ Candidate│  │    MODULE 2         │
│ Filter   │  │    Adaptive Query   │  → top-K triples T_k(e, S)
│ (top-10) │  │    (per candidate)  │
└────┬─────┘  └──────────┬──────────┘
     └─────────┬──────────┘
               ▼
     ┌─────────────────────┐
     │    MODULE 3         │
     │    LLM Verbalizer   │  → verbalized descriptions {v_i}
     │    ★ NOVELTY        │
     └──────────┬──────────┘
                ▼
     ┌─────────────────────┐
     │    MODULE 4         │
     │    Prompt Builder   │  → enriched prompt P(e, S)
     └──────────┬──────────┘
                ▼
     ┌─────────────────────┐
     │    MODULE 5         │
     │    Scoring &        │  → score(e, S) cho mỗi candidate
     │    Prediction       │
     └──────────┬──────────┘
                ▼
OUTPUT: e* = argmax score(e, S)
```

### 3.2 Hai phiên bản pipeline

| Phiên bản | Verbalizer | Mục đích |
|---|---|---|
| `Ours-Template` | Template cứng | Baseline của mình — implement trước |
| `Ours-LLM` | LLM context-aware | **Model chính** — implement sau |

Ablation: `Ours-LLM` vs `Ours-Template` chứng minh LLM Verbalizer có đóng góp thực sự.

---

## 4. Module 1 — Instance Encoder

### 4.1 Implementation

```python
# src/encoder.py

from transformers import AutoTokenizer, AutoModel
import torch

class InstanceEncoder:
    def __init__(self, model_name: str = "roberta-base"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
    
    def encode(self, sentence: str, trigger_pos: int) -> dict:
        """
        Returns:
            cls_vec:     tensor(768,) — đại diện toàn câu
            trigger_vec: tensor(768,) — đại diện trigger word
        """
        inputs = self.tokenizer(
            sentence, return_tensors="pt",
            max_length=128, truncation=True
        )
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        hidden = outputs.last_hidden_state  # (1, seq_len, 768)
        
        # Map word position → token position
        word_ids = inputs.word_ids(batch_index=0)
        token_pos = next(i for i, wid in enumerate(word_ids)
                         if wid == trigger_pos)
        
        return {
            "cls_vec":     hidden[0, 0, :].clone(),
            "trigger_vec": hidden[0, token_pos, :].clone(),
        }
    
    def encode_text(self, text: str) -> torch.Tensor:
        """Encode text ngắn — dùng cho triple embedding."""
        inputs = self.tokenizer(
            text, return_tensors="pt", max_length=64, truncation=True
        )
        with torch.no_grad():
            out = self.model(**inputs)
        return out.last_hidden_state[0, 0, :]
```

### 4.2 Model được dùng

**Thực nghiệm chính:** `roberta-base` (125M params)

---

## 5. Module 2 — Adaptive Ontology Query

### 5.1 Cấu trúc Ontology

```python
# data/ontology/triples.json — 3804 triples, format: [head, relation, tail]
SAMPLE_TRIPLES = [
    ["Arrest",    "BEFORE",   "Trial"],
    ["Arrest",    "CAUSEDBY", "Robbery"],
    ["Arrest",    "COSUPER",  "Convict"],
    ["Arrest",    "SUBSUPER", "Justice"],
    ["Attack",    "CAUSE",    "Arrest"],
    ["Killing",   "CAUSE",    "Death"],
    ["Die",       "SUBSUPER", "Life"],
    # ...
]
```

### 5.2 Implementation

```python
# src/ontology_query.py

import torch.nn.functional as F

class AdaptiveOntologyQuery:
    """
    Trả về top-K triple liên quan nhất đến event_type VÀ câu văn.
    """
    
    def __init__(self, triples: list, encoder):
        self.triples = triples
        # Pre-compute embedding cho tất cả triple
        self.triple_embeddings = {
            tuple(t): encoder.encode_text(f"{t[0]} {t[1]} {t[2]}")
            for t in triples
        }
    
    def query(self, sentence_vec, event_type: str, k: int = 3) -> list:
        """
        Trả về top-K triple sorted by cosine similarity với câu văn.
        """
        candidates = [
            t for t in self.triples
            if t[0] == event_type or t[2] == event_type
        ]
        
        if not candidates:
            return []
        
        scored = [
            (t, F.cosine_similarity(
                sentence_vec.unsqueeze(0),
                self.triple_embeddings[tuple(t)].unsqueeze(0)
            ).item())
            for t in candidates
        ]
        
        scored.sort(key=lambda x: x[1], reverse=True)
        return [t for t, _ in scored[:k]]
```

### 5.3 Hyperparameter

| Param | Mặc định | Ablate với |
|---|---|---|
| `k` (số triple) | **3** | 1, 2, 3, 5 |
| `top_n_candidates` | **10** | 5, 10, 15 |

---

## 6. Module 3 — LLM Verbalizer ★

### 6.1 Phiên bản A — Template (implement trước)

```python
# src/verbalizer.py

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
    
    def verbalize(self, head, relation, tail, sentence=None) -> str:
        template = self.TEMPLATES.get(relation, "{head} relates to {tail}.")
        return template.format(head=head, tail=tail)
```

### 6.2 Phiên bản B — LLM context-aware (novelty chính)

```python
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
    
    PROMPT = (
        'Sentence: "{sentence}"\n\n'
        'Knowledge triple: ({head}, {relation}, {tail})\n'
        'Meaning: {meaning}\n\n'
        'Write ONE natural English sentence (15-25 words) explaining '
        'the {relation} relationship between {head} and {tail}, '
        'specifically relevant to the given sentence.\n'
        'Output only the sentence:'
    )
    
    def __init__(self, model_name="google/flan-t5-xl"):
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.eval()
    
    def verbalize(self, head, relation, tail, sentence) -> str:
        prompt = self.PROMPT.format(
            sentence=sentence, head=head,
            relation=relation, tail=tail,
            meaning=self.RELATION_MEANINGS.get(relation, "related to")
        )
        inputs = self.tok(prompt, return_tensors="pt",
                          max_length=256, truncation=True)
        with torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=60,
                num_beams=4, do_sample=False
            )
        return self.tok.decode(out[0], skip_special_tokens=True).strip()
```

### 6.3 So sánh output

```
Triple: (Die, BEFORE, Legal-Rulings)
Câu: "Officers were charged with Glover's death."

TemplateVerbalizer:
  → "Die typically occurs before Legal-Rulings."

LLMVerbalizer:
  → "A death event in this context typically precedes formal
     legal proceedings against those responsible."
```

### 6.4 Caching (quan trọng)

```python
import hashlib, json, os

class CachedVerbalizer:
    def __init__(self, verbalizer, cache_path="cache/verbalized.json"):
        self.verbalizer = verbalizer
        self.cache_path = cache_path
        self.cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    
    def verbalize(self, head, relation, tail, sentence) -> str:
        key = hashlib.md5(f"{head}|{relation}|{tail}|{sentence}".encode()).hexdigest()
        if key not in self.cache:
            self.cache[key] = self.verbalizer.verbalize(head, relation, tail, sentence)
            os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
            json.dump(self.cache, open(self.cache_path, "w"), indent=2)
        return self.cache[key]
```

### 6.5 Model options

| Model | VRAM | Khi nào dùng |
|---|---|---|
| `flan-t5-large` | 3GB | Debug, develop |
| `flan-t5-xl` | 8GB | **Thực nghiệm chính** |
| `Llama-3-8B-Instruct` | 16GB | Nếu cần kết quả tốt nhất |

---

## 7. Module 4 — Prompt Builder

### 7.1 Implementation

```python
# src/prompt_builder.py

class PromptBuilder:
    
    TEMPLATE = (
        "You are an expert in event detection.\n\n"
        'Sentence: "{sentence}"\n'
        'Focus word: "{trigger}"\n\n'
        "Candidate event type: {event_type}\n"
        "Definition: {definition}\n\n"
        "Relevant knowledge:\n{knowledge}\n\n"
        'Does the word "{trigger}" in this sentence trigger '
        "a {event_type} event?\n"
        "Respond with a confidence score from 0.0 to 1.0. "
        "Output only the number."
    )
    
    def __init__(self, definitions: dict):
        self.definitions = definitions
    
    def build(self, sentence, trigger, event_type, verbalized_triples) -> str:
        definition = self.definitions.get(
            event_type, f"An event of type {event_type}."
        )
        knowledge = "\n".join(f"- {d}" for d in verbalized_triples) \
                    if verbalized_triples else "- No additional knowledge."
        
        return self.TEMPLATE.format(
            sentence=sentence, trigger=trigger,
            event_type=event_type, definition=definition,
            knowledge=knowledge
        )
```

### 7.2 Event definitions file

Cần tạo `data/ontology/event_definitions.json` — định nghĩa ngắn gọn cho 100 event type:

```json
{
  "Die":        "Someone or something ceases to live.",
  "Killing":    "An act intentionally causes the death of someone.",
  "Arrest":     "Someone is taken into legal custody by authorities.",
  "Convict":    "A court finds someone guilty of a crime.",
  "Attack":     "An aggressive physical action against a target.",
  "Pardon":     "An official forgiveness or exemption from punishment.",
  "...":        "..."
}
```

---

## 8. Module 5 — Scoring & Prediction

### 8.1 Full Predictor

```python
# src/predictor.py

class OntologyPromptPredictor:
    
    def __init__(self, encoder, query, verbalizer, builder,
                 scorer_model, scorer_tokenizer, candidate_filter,
                 k_triples=3):
        self.encoder   = encoder
        self.query     = query
        self.verbalizer= verbalizer
        self.builder   = builder
        self.scorer_m  = scorer_model
        self.scorer_t  = scorer_tokenizer
        self.filter    = candidate_filter
        self.k         = k_triples
    
    def predict(self, sentence: str, trigger: str, trigger_pos: int) -> dict:
        # Module 1
        enc = self.encoder.encode(sentence, trigger_pos)
        
        # Module 2a
        candidates = self.filter.filter(enc["trigger_vec"], top_n=10)
        
        scores = {}
        for et in candidates:
            # Module 2b
            triples = self.query.query(enc["cls_vec"], et, k=self.k)
            
            # Module 3
            verbalized = [
                self.verbalizer.verbalize(h, r, t, sentence)
                for h, r, t in triples
            ]
            
            # Module 4
            prompt = self.builder.build(sentence, trigger, et, verbalized)
            
            # Module 5
            scores[et] = self._score(prompt)
        
        return {
            "predicted": max(scores, key=scores.get),
            "scores": scores
        }
    
    def _score(self, prompt: str) -> float:
        import re, torch
        inputs = self.scorer_t(
            prompt, return_tensors="pt", max_length=512, truncation=True
        )
        with torch.no_grad():
            out = self.scorer_m.generate(**inputs, max_new_tokens=10, do_sample=False)
        response = self.scorer_t.decode(out[0], skip_special_tokens=True).strip()
        
        nums = re.findall(r'\d+\.?\d*', response)
        if nums:
            return max(0.0, min(1.0, float(nums[0])))
        return 0.8 if "yes" in response.lower() else 0.2
```

---

## 9. Dataset & Experimental Setup

### 9.1 OntoEvent

**Nguồn:** https://github.com/231sm/Reasoning_In_EE

```
Documents:  4,115 | Instances: 60,546
Supertypes: 13    | Subtypes:  100
E-E Triples: 3,804
```

### 9.2 Data splits

**Overall:** Train 80% / Val 10% / Test 10% (split theo instance, seed=42)

**Few-shot:**
```python
ratios = [0.01, 0.05, 0.10, 0.15, 0.20]
seeds  = [42, 123, 456, 789, 2024]
# Report: mean ± std trên 5 seeds
```

**Zero-shot:**
```
Train: 80 event types  (80 loại)
Val:   10 event types  (10 loại MỚI — chưa thấy trong train)
Test:  10 event types  (10 loại MỚI — chưa thấy trong train)
```

### 9.3 Hyperparameters

```python
CONFIG = {
    "encoder_model":     "roberta-base",
    "max_seq_length":    128,
    "k_triples":         3,
    "top_n_candidates":  10,
    "verbalizer_model":  "google/flan-t5-xl",
    "verbalizer_max_tokens": 60,
    "scorer_temp":       0.0,
    "batch_size":        32,
    "random_seed":       42,
}
```

---

## 10. Baselines cần so sánh

| Model | Loại | Mục đích |
|---|---|---|
| `ProtoNet` | Metric-based, không ontology | Chứng minh đóng góp của ontology |
| `OntoED` | Ontology embedding, không LLM prompt | Chứng minh đóng góp của LLM prompting |
| `RCEE` | LLM QA-style, không ontology | Chứng minh ontology knowledge có ích |
| `Manual Prompt` | LLM với prompt viết tay | Chứng minh auto-generation tốt hơn |
| `Ours-Template` | Pipeline đầy đủ, template verbalizer | Baseline của mình |
| `Ours-LLM` | Pipeline đầy đủ, LLM verbalizer | **Model chính** |

---

## 11. Evaluation Protocol

### 11.1 Metrics

```python
from sklearn.metrics import precision_score, recall_score, f1_score

def compute_metrics(y_true, y_pred):
    return {
        "micro_f1":        f1_score(y_true, y_pred, average="micro"),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall":    recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1":        f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
```

**Metric chính:** `micro_f1` (theo chuẩn của OntoED paper).  
Report format: `74.92 ± 1.07` (mean ± std trên 5 seeds).

### 11.2 Error Analysis

Phân tích lỗi theo 3 loại:

```
Loại 1 — Similar structure:
  Hai event type có cùng supertype và neighbor triples giống nhau
  Ví dụ: Robbery và Kidnapping đều thuộc Crime, đều có (*, CAUSE, Arrest)

Loại 2 — Ontology confusion:
  Lỗi do quan hệ trong ontology gây nhầm lẫn

Loại 3 — Ambiguous trigger:
  Cùng từ có thể là trigger của nhiều event type khác nhau
```

---

## 12. Ablation Study Plan

### 12.1 Variants

| Variant | Thay đổi | Câu hỏi nghiên cứu |
|---|---|---|
| `Ours-LLM` (full) | — | Model chính |
| `Ours-Template` | Template thay LLM Verbalizer | LLM Verbalizer tốt hơn template bao nhiêu? |
| `w/o Adaptive Query` | Lấy tất cả triple | Adaptive selection quan trọng không? |
| `w/o Ontology` | Không dùng ontology | Ontology đóng góp bao nhiêu? |
| `k=1` | Chỉ 1 triple | Số triple ảnh hưởng thế nào? |
| `k=5` | 5 triple | Nhiều hơn có tốt hơn không? |

### 12.2 Kết quả thực tế (cập nhật tháng 4/2026)

**Đã chạy:**

| Variant | micro_f1 | macro_f1 | Ghi chú |
|---|---|---|---|
| Ours-Template v1 (top-10 flat, K=3) | **57.42%** | 52.78% | Full test 6097 inst, ~27h |
| Ours-Template v2 (sibling expand, K=5) | **57.42%** | 53.39% | Full test, ~27h — không cải thiện |
| Ours-Template v3 (hierarchical) | ~53% | — | Dừng sớm — tệ hơn v1 |
| Ours-LLM (gpt-5-nano verbalize+score) | **đang chạy** | — | 295 inst stratified, ~1.5h |

**Mục tiêu điều chỉnh:**

```
Ours-LLM (full)          ≥60-65%  ← mục tiêu thực tế sau khi thấy gap
Ours-Template            ~57-58%  ← kết quả thực tế
OntoED (reproduce)       ~74-75%  ← từ bài báo gốc (chưa reproduce)
ProtoNet                 ~60-63%  ← chưa chạy
```

**Bottleneck thực tế:**
- Filter miss ~20%: 20% instances không bao giờ có gold trong candidates
- Scorer accuracy ~72% khi gold trong candidates
- → max achievable với pipeline hiện tại ≈ 0.80 × 0.90 = 72% (nếu scorer đạt lý tưởng)
- → thực tế: 0.80 × 0.72 = 57.4%

**Điều cần làm để đạt ≥72%:**
1. Filter miss xuống <5% (tăng top_n hoặc dùng fine-tuned filter)
2. Scorer accuracy lên >85% (LLM verbalizer + better prompt differentiation)

---

## 13. Kế hoạch implement theo tuần

### Giai đoạn 1 — Nền tảng (Tuần 1-4, tháng 9-10/2025)

| Tuần | Việc làm | Kiểm chứng |
|---|---|---|
| 1 | Clone OntoED repo, setup môi trường, đọc code | Chạy được OntoED gốc |
| 2 | Hiểu OntoEvent dataset, viết data loader | Load được dataset, in 10 sample |
| 3 | Implement InstanceEncoder + CandidateFilter | Encode câu → vector, filter ra top-10 |
| 4 | Implement và chạy ProtoNet baseline | F1 > 60% |

**Checkpoint:** OntoED reproduce thành công + ProtoNet F1 > 60%.

---

### Giai đoạn 2 — Core Pipeline v1 (Tuần 5-8, tháng 11-12/2025)

| Tuần | Việc làm | Kiểm chứng |
|---|---|---|
| 5 | Implement AdaptiveOntologyQuery + pre-compute embeddings | Query trả về top-3 triples hợp lý |
| 6 | Implement TemplateVerbalizer + EventDefinitions file | Verbalize 20 triple mẫu, check tay |
| 7 | Implement PromptBuilder + EventScorer | Prompt nhìn đúng, scorer parse được float |
| 8 | Chạy Ours-Template trên OntoEvent overall + fewshot | Có bảng so sánh đầu tiên |

**Checkpoint:** Ours-Template F1 ≥ OntoED.

---

### Giai đoạn 3 — LLM Verbalizer + Phân tích (tháng 4/2026)

| Việc làm | Trạng thái | Ghi chú |
|---|---|---|
| OpenAIVerbalizer (gpt-5-nano) | DONE | CachedVerbalizer wrap, 551 triples cached |
| Chạy Ours-LLM small set (295 inst) | RUNNING | results/llm_small/ |
| So sánh Template vs LLM verbalizer | pending kết quả | ~1.5h |
| Chạy Ours-LLM full test (6097 inst) | pending | ~30h nếu LLM giúp ích |
| ProtoNet baseline | TODO | cần implement |
| Few-shot evaluation | TODO | sau khi có Ours-LLM full |
| Error analysis | TODO | |

**Verbalizer hiện dùng:** gpt-5-nano (không dùng Flan-T5 nữa)  
**LLM Scorer:** gpt-5-nano OpenAIListwiseScorer (1 API call/instance)

**Checkpoint mới:** Ours-LLM > Ours-Template ít nhất +1% F1 trên 295 inst.

---

### Giai đoạn 4 — Viết luận văn (Tuần 13+, tháng 3-6/2026)

| Thời gian | Việc làm |
|---|---|
| Tháng 3-4/2026 | Phân tích sâu kết quả, viết case study, error analysis |
| Tháng 4-5/2026 | Viết Introduction, Related Work, Methodology |
| Tháng 5-6/2026 | Viết Experiments, Analysis, Conclusion + revise |
| Tháng 6/2026 | Bảo vệ |

---

## 14. Cấu trúc thư mục dự án

```
thesis-onto-prompt/
│
├── data/
│   ├── raw/OntoEvent/              # Clone từ GitHub
│   ├── processed/
│   │   ├── train_processed.json
│   │   ├── val_processed.json
│   │   └── test_processed.json
│   └── ontology/
│       ├── triples.json            # 3804 triples
│       └── event_definitions.json  # Định nghĩa 100 event type
│
├── src/
│   ├── encoder.py          # Module 1: InstanceEncoder
│   ├── ontology_query.py   # Module 2: AdaptiveOntologyQuery
│   ├── verbalizer.py       # Module 3: Template + LLM Verbalizer
│   ├── prompt_builder.py   # Module 4: PromptBuilder
│   ├── scorer.py           # Module 5: CandidateFilter + EventScorer
│   ├── predictor.py        # Full pipeline
│   └── utils.py            # Seed, logging, metrics
│
├── baselines/
│   ├── protonet.py
│   ├── ontoed_wrapper.py   # Wrap OntoED original code
│   └── manual_prompt.py
│
├── experiments/
│   ├── run_overall.py
│   ├── run_fewshot.py
│   ├── run_zeroshot.py
│   └── run_ablation.py
│
├── cache/
│   └── verbalized.json     # Cache LLM Verbalizer output
│
├── results/                # Output của tất cả experiments
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_verbalization_quality.ipynb
│   └── 03_error_analysis.ipynb
│
├── config.py               # Tất cả hyperparameter
├── requirements.txt
├── spec.md                 # File này
└── README.md
```

---

## 15. Checklist trước khi bảo vệ

### Kết quả thực nghiệm bắt buộc

- [ ] Overall micro_f1 so sánh với ít nhất 4 baseline
- [ ] Few-shot F1 tại 5 ratios (1%, 5%, 10%, 15%, 20%), mỗi cái mean ± std (5 seeds)
- [ ] Zero-shot F1 so sánh với OntoED và RCEE
- [ ] Ablation: ít nhất 4 variants (full, w/o LLM verb, w/o adaptive, w/o ontology)
- [ ] Ours-LLM vs Ours-Template: chênh lệch > 1% F1

### Phân tích bắt buộc

- [ ] Error analysis: 10+ ví dụ cụ thể, phân theo 3 loại lỗi
- [ ] Case study thành công: 3 ví dụ pipeline hoạt động tốt
- [ ] Case study thất bại: 2 ví dụ pipeline thất bại + phân tích nguyên nhân
- [ ] So sánh output Template vs LLM Verbalizer: 5 ví dụ cụ thể

### Câu hỏi hội đồng thường gặp — chuẩn bị trả lời

1. **Tại sao k=3?** → Dẫn sang bảng ablation với k=1,2,3,5
2. **LLM Verbalizer có hallucinate không?** → Temperature thấp + caching cho phép kiểm tra tay; thêm filter nếu cần
3. **Chi phí inference so với baseline?** → Chuẩn bị số liệu thời gian chạy
4. **Mở rộng sang tiếng Việt như thế nào?** → Ontology language-agnostic, Verbalizer chỉ cần thay ngôn ngữ output, không cần data VN
5. **Kết quả trên ACE 2005?** → Phạm vi đề tài là OntoEvent; ACE 2005 là future work
6. **Ontology có thể tự động xây không?** → OntoEvent đã có sẵn; EOAC-LLM (2025) cho thấy có thể tự động hóa trong future work

---

## Phụ lục A — Ví dụ inference đầy đủ

```
INPUT:
  Sentence:    "Former NOPD officer David Warren shot and killed Henry Glover."
  Trigger:     "killed"
  Trigger pos: 7

MODULE 1 — Encode:
  cls_vec:     tensor(768,)
  trigger_vec: tensor(768,)

MODULE 2a — Candidate Filter (top-5):
  1. Killing  score=0.89
  2. Attack   score=0.82
  3. Die      score=0.78
  4. Violence score=0.71
  5. Conflict score=0.65

MODULE 2b — Adaptive Query cho "Killing" (k=3):
  (Killing, CAUSE,    Death)    sim=0.84
  (Killing, COSUPER,  Attack)   sim=0.76
  (Killing, SUBSUPER, Conflict) sim=0.71

MODULE 3 — LLM Verbalizer:
  → "A killing event directly results in the death of the victim."
  → "Killing and Attack are closely related violent event types."
  → "Killing is a specific subtype of conflict events."

MODULE 4 — Prompt:
  You are an expert in event detection.
  Sentence: "Former NOPD officer David Warren shot and killed Henry Glover."
  Focus word: "killed"
  Candidate event type: Killing
  Definition: An act intentionally causes the death of someone.
  Relevant knowledge:
  - A killing event directly results in the death of the victim.
  - Killing and Attack are closely related violent event types.
  - Killing is a specific subtype of conflict events.
  Does the word "killed" trigger a Killing event?
  Output a score 0.0 to 1.0:

MODULE 5 — Scores:
  Killing:  0.95 ← winner
  Attack:   0.61
  Die:      0.38

OUTPUT: "Killing" ✓ CORRECT
```

---

## Phụ lục B — Tài liệu tham khảo chính

```
[1] Deng et al. (2021). OntoED: Low-resource Event Detection with Ontology Embedding.
    ACL 2021. → Paper nền tảng, đọc kỹ nhất.
    Code: https://github.com/231sm/Reasoning_In_EE

[2] Sainz et al. (2024). GoLLIE: Annotation Guidelines Improve Zero-Shot IE.
    ICLR 2024. → Gần nhất với đề tài, cần phân biệt novelty.

[3] Wang et al. (2025). Instruction-Tuning LLMs for EE with Annotation Guidelines.
    ACL Findings 2025. → Rất gần, đọc để update comparison.

[4] Li et al. (2024). KnowCoder: Coding Structured Knowledge into LLMs.
    ACL 2024. → Structured knowledge + LLM.

[5] Snell et al. (2017). Prototypical Networks for Few-shot Learning.
    NeurIPS 2017. → Cơ sở của Prototype approach.

[6] Devlin et al. (2019). BERT. NAACL 2019. → Encoder backbone.

[7] Liu et al. (2020). RCEE: Event Extraction as MRC. EMNLP 2020.
    → Baseline quan trọng.

[8] Tong et al. (2020). EKD: ED via Open-domain Trigger Knowledge. ACL 2020.
    → Baseline bổ sung.
```

---

*Tài liệu này là spec sống — cập nhật theo tiến độ thực nghiệm.*  
*Khi thay đổi thiết kế lớn, ghi chú vào đây với ngày và lý do.*
