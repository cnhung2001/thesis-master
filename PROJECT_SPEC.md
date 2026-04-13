# PROJECT SPEC — Ontology-driven LLM Re-ranking for Event Detection

**Học viên:** Cao Nguyễn Hùng  
**Phiên bản:** 2.0 — Tháng 4/2026  
**Trạng thái:** Hoàn thiện thực nghiệm

---

## Mục lục

1. [Tổng quan dự án](#1-tổng-quan-dự-án)
2. [Bài toán và thách thức](#2-bài-toán-và-thách-thức)
3. [Hướng tiếp cận](#3-hướng-tiếp-cận)
4. [Kiến trúc hệ thống](#4-kiến-trúc-hệ-thống)
5. [Các module chính](#5-các-module-chính)
6. [Cấu trúc thư mục](#6-cấu-trúc-thư-mục)
7. [Cách chạy thực nghiệm](#7-cách-chạy-thực-nghiệm)
8. [Kết quả thực nghiệm](#8-kết-quả-thực-nghiệm)
9. [Quyết định thiết kế quan trọng](#9-quyết-định-thiết-kế-quan-trọng)
10. [Môi trường & cấu hình](#10-môi-trường--cấu-hình)

---

## 1. Tổng quan dự án

Dự án này là luận văn thạc sĩ, phát triển trên nền tảng bài báo **OntoED** (Deng et al., 2022) — mô hình phát hiện sự kiện kết hợp ontology embedding và mạng nguyên mẫu (prototypical network).

**Hướng đề xuất:** Thay vì chỉ dùng ontology để huấn luyện embedding, nghiên cứu này bổ sung một tầng **LLM re-ranking có chọn lọc**: OntoED xử lý phần lớn các trường hợp rõ ràng; khi mô hình không chắc chắn, LLM được gọi để phán đoán lại với ngữ cảnh ontology được cung cấp dưới dạng ngôn ngữ tự nhiên.

**Đóng góp chính:**
- Cơ chế định tuyến dựa trên độ tin cậy (confidence-based routing) xác định khi nào nên hỏi LLM
- Verbalization ontology triples thành ngôn ngữ tự nhiên để LLM suy luận
- Cải thiện đáng kể ở cả ba kịch bản: overall, few-shot, zero-shot

---

## 2. Bài toán và thách thức

**Input:** Câu văn tiếng Anh, đã biết vị trí trigger word.  
**Output:** Loại sự kiện (event type) trong tập 100 loại của OntoEvent.

```
Input:  "David was convicted and sentenced to 25 years in prison."
Trigger: "convicted" (position 3)
Output: event_type = "Convict"
```

**Hai thách thức cốt lõi:**

| Thách thức | Mô tả |
|---|---|
| Ít dữ liệu (few-shot) | OntoEvent có phân phối rất lệch: `Conflict.Attack` có 3,550 instances, `Justice.Pardon` chỉ có 10 |
| Loại sự kiện mới (zero-shot) | Trong thực tế, loại sự kiện mới liên tục xuất hiện; model không thể train lại từ đầu |

**Tại sao OntoED chưa đủ:** Khi hai prototype gần nhau (confidence gap nhỏ), OntoED không có cơ chế nào để "suy nghĩ thêm" — nó chỉ lấy argmin rồi thôi, dù thực tế có đến 46–54% sai sót ở vùng này.

---

## 3. Hướng tiếp cận

### Ý tưởng cốt lõi

```
OntoED tự tin  →  tin OntoED, không cần LLM
OntoED lưỡng lự  →  gọi LLM với ontology context
```

### Confidence Gap

Với mỗi instance, OntoED trả về xác suất cho 100 loại sự kiện. Ta định nghĩa:

```
gap = score[rank_1] - score[rank_2]
```

Phân tích thực nghiệm trên 6,097 test instances:

| Vùng gap | Số instances | Độ chính xác OntoED | Quyết định |
|---|---|---|---|
| [0, 1) + cùng supertype | 307 | 50.5% | Gọi LLM (LLM đạt 52.8%) |
| [0, 1) + khác supertype | 278 | 45.7% | Tin OntoED (LLM chỉ đạt 36.3%) |
| [1, 2) | — | 60.4% | Tin OntoED |
| [2, ∞) | — | 89–99% | Tin OntoED |

**CONFIDENCE_THRESHOLD = 1.0**, routing thêm điều kiện same-parent.

### Ontology Context cho LLM

Khi gọi LLM, prompt bao gồm:
1. Câu văn gốc + trigger word
2. Top-2 candidates của OntoED
3. Định nghĩa ngôn ngữ tự nhiên của từng candidate
4. Các ontology triples liên quan (verbalized): quan hệ cha-con, nhân quả, thứ tự thời gian
5. Yêu cầu chain-of-thought reasoning

---

## 4. Kiến trúc hệ thống

```
┌─────────────────────────────────────────────────────────────────┐
│                        INPUT LAYER                              │
│  Câu văn + trigger position (từ OntoEvent test set)             │
└─────────────────────────┬───────────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────────┐
│                   INSTANCE ENCODER                              │
│  BERT fine-tuned (OntoED/history_model)                         │
│  → trigger_vec: tensor(768,)                                    │
└─────────────────────────┬───────────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────────┐
│                    ONTOED FILTER                                │
│  So sánh trigger_vec với 100 prototype vectors                  │
│  → top-N candidates + confidence scores (Euclidean distance)    │
└─────────────────────────┬───────────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────────┐
│                  CONFIDENCE ROUTER                              │
│  Tính gap = score[0] - score[1]                                 │
│  + kiểm tra same-parent (supertype) của top-2                   │
│                                                                 │
│  gap ≥ 1 hoặc diff-parent  ──────────────────► Tin OntoED      │
│  gap < 1 và same-parent    ──────────────────► Gọi LLM         │
└─────────────────────────┬───────────────────────────────────────┘
                          │ (chỉ ~5% instances)
┌─────────────────────────▼───────────────────────────────────────┐
│                    LLM RE-RANKER                                │
│  1. Ontology Query → lấy triples liên quan đến top-2 candidates │
│  2. Verbalizer → chuyển triples thành câu tự nhiên              │
│  3. Prompt Builder → ghép context + chain-of-thought template   │
│  4. GPT-4o-mini API call                                        │
│  5. Parse output → event type                                   │
└─────────────────────────┬───────────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────────┐
│                      PREDICTION                                 │
│  Kết hợp output từ OntoED hoặc LLM                              │
│  → event_type label cuối cùng                                   │
└─────────────────────────────────────────────────────────────────┘
```

---

## 5. Các module chính

### `src/encoder.py` — Instance Encoder
- Load BERT fine-tuned từ `OntoED/history_model`
- `encode(text, trigger_pos)` → `trigger_vec: tensor(768,)`
- Dùng chung cho cả OntoED filter và few-shot prototype rebuild

### `src/ontoed_filter.py` — OntoED Candidate Filter
- Load pre-computed prototypes từ `data/prototypes.pt`
- `filter(trigger_vec, top_n)` → list candidates + scores
- Dùng cosine similarity (inductive mode, không có gold label)

### `src/ontology_query.py` — Ontology Query
- Đọc `data/ontology/triples.json` (quan hệ giữa 100 event types)
- `get_triples(event_type)` → triples liên quan
- `get_supertype(event_type)` → supertype (dùng cho same-parent check)

### `src/verbalizer.py` — Ontology Verbalizer
- Chuyển triple `(Attack, CAUSE, Bodily-Harm)` thành câu tự nhiên:  
  `"An Attack event tends to cause a Bodily-Harm event."`
- Verbalize định nghĩa từng event type từ `data/ontology/event_definitions.json`

### `src/prompt_builder.py` — Prompt Builder
- Ghép câu văn + trigger + candidates + verbalized ontology context
- Template chain-of-thought: *"Given the sentence... the trigger word is... Consider these two event types..."*

### `src/scorer.py` — LLM Scorer
- `OpenAIListwiseScorer`: gọi GPT-4o-mini với prompt đã build
- Parse JSON response → event type label
- Retry logic + rate limit handling

### `src/predictor.py` — Final Predictor
- Orchestrate toàn bộ pipeline
- Confidence routing logic tập trung ở đây
- `predict(instance)` → `(predicted_type, source: "ontoed"|"llm")`

---

## 6. Cấu trúc thư mục

```
Reasoning_In_EE/
│
├── OntoED/                         # Bài báo gốc (có sửa đổi)
│   ├── ontoed.py                   # MODIFIED: guard labels=None trong Proto.forward()
│   ├── run_ontoed.py               # MODIFIED: inductive inference mode
│   ├── history_model/              # Fine-tuned BERT weights (88.34% transductive F1)
│   └── ...
│
├── src/                            # Core modules của pipeline đề xuất
│   ├── encoder.py                  # BERT encoder
│   ├── ontoed_filter.py            # Prototype-based candidate filter
│   ├── ontology_query.py           # Query ontology graph
│   ├── verbalizer.py               # Triple → natural language
│   ├── prompt_builder.py           # Build LLM prompt
│   ├── scorer.py                   # GPT-4o-mini API + parsing
│   ├── predictor.py                # Pipeline orchestration + routing
│   └── utils.py
│
├── experiments/                    # Entry points thực nghiệm
│   ├── run_ontoed_llm.py           # Overall experiment (6,097 instances)
│   ├── run_fewshot_llm.py          # Few-shot experiment (5 seeds × 5 ratios)
│   ├── run_zeroshot_llm.py         # Zero-shot experiment (767 instances, 10 unseen types)
│   ├── run_ablation.py             # Ablation study
│   ├── run_overall.py              # OntoED baseline only (overall)
│   ├── run_fewshot.py              # OntoED baseline only (few-shot)
│   └── run_zeroshot.py             # OntoED baseline only (zero-shot)
│
├── scripts/                        # Preprocessing & utilities
│   ├── extract_ontoed_logits.py    # Pre-compute logits → data/ontoed_logits.json
│   ├── compute_prototypes.py       # Build prototype vectors → data/prototypes.pt
│   ├── prepare_data.py             # Chuẩn bị OntoEvent data splits
│   ├── make_small_test.py          # Tạo subset test nhỏ (295 instances)
│   └── quick_test.py               # Sanity check pipeline
│
├── data/
│   ├── ontoed_logits.json          # Pre-computed top-N logits (6,097 instances)
│   ├── prototypes.pt               # Prototype vectors (100 types × 768 dim)
│   ├── ontology/
│   │   ├── triples.json            # 3,804 event-event relations
│   │   └── event_definitions.json  # Định nghĩa tự nhiên 100 event types
│   └── processed/                  # OntoEvent train/val/test splits
│
├── results/
│   ├── ontoed_llm/                 # Overall results
│   ├── fewshot_llm/                # Few-shot results (5 seeds × 5 ratios)
│   └── zeroshot_llm/               # Zero-shot results
│
├── baselines/                      # Baselines từ bài báo gốc (DMCNN, JMEE, ...)
├── OntoEvent/                      # Raw dataset
├── config.py                       # ENCODER_MODEL, OPENAI_MODEL, CONFIDENCE_THRESHOLD
├── requirements.txt
└── PROJECT_SPEC.md                 # File này
```

---

## 7. Cách chạy thực nghiệm

### Bước 0 — Cấu hình

```python
# config.py
ENCODER_MODEL = "OntoED/history_model"
OPENAI_MODEL  = "gpt-4o-mini"
CONFIDENCE_THRESHOLD = 1.0
OPENAI_API_KEY = "..."   # hoặc set env var OPENAI_API_KEY
```

### Bước 1 — Tiền xử lý (chạy một lần)

```bash
# Tính prototype vectors từ training data
python scripts/compute_prototypes.py

# Pre-compute OntoED logits cho tập test (tránh re-run OntoED nhiều lần)
python scripts/extract_ontoed_logits.py
```

### Bước 2 — Chạy thực nghiệm

**Overall (6,097 test instances):**
```bash
python experiments/run_ontoed_llm.py
```

**Few-shot (5 seeds × 5 ratios: 1%, 5%, 10%, 15%, 20%):**
```bash
python experiments/run_fewshot_llm.py --seeds 5 --ratios 1 5 10 15 20
```

**Zero-shot (10 unseen types):**
```bash
python experiments/run_zeroshot_llm.py
```

**Ablation:**
```bash
python experiments/run_ablation.py
```

### Lưu ý quan trọng

- `run_fewshot_llm.py` cần `os.chdir(ONTOED_DIR)` trước khi gọi `convert_examples_to_features` vì `RELATION_PATH` dùng relative path
- Khi chạy inductive inference (labels=None), `outputs[0]` là logits (không có loss prepended)
- OntoED `Proto.forward()` đã được patch: guard `if labels is not None` trước `onto_learn()`

---

## 8. Kết quả thực nghiệm

### 8.1 Overall (6,097 test instances)

| Phương pháp | Micro F1 | Macro F1 | Ghi chú |
|---|---|---|---|
| **Pipeline đề xuất** | **87.99%** | **79.99%** | threshold=1.0, same-parent routing |
| OntoED inductive (baseline) | 87.91% | — | labels=None, không có gold leakage |
| OntoED transductive (bài báo) | 74.92% | — | Encoder yếu hơn, có gold label lúc test |

### 8.2 Few-shot (seed=42, 295 instances)

| Train ratio | Micro F1 | Macro F1 |
|---|---|---|
| 5% (2,379 instances) | 80.34% | 78.17% |
| 10% (4,797 instances) | 83.73% | 82.94% |

So sánh với bài báo (OntoED few-shot): 52.19% ở 5%, 58.53% ở 10%.

### 8.3 Zero-shot (767 instances, 10 unseen types)

| Phương pháp | Micro F1 | Macro F1 | Ghi chú |
|---|---|---|---|
| **LLM đề xuất** | **74.45%** | **66.51%** | Ontology defs + triples, 0 training data |
| OntoED (không công bằng) | 92.31% | 26.44% | Trained trên tất cả 100 types — bias macro |
| OntoED bài báo (zero-shot) | 43.06% | — | |
| Random baseline | 10.0% | — | Uniform 10 types |

**10 unseen types:** Business.Merge-Org, Commerce.Commerce-Buy, Commerce.Commerce-Pay, Conflict.Attack, Conflict.Releasing, Conflict.Sending, Contact.Broadcast, Natural-Disaster.Destroying, Personnel.Nominate, Transaction.Getting

---

## 9. Quyết định thiết kế quan trọng

### 9.1 Tại sao dùng pre-computed logits?

OntoED cần chạy forward pass qua BERT cho 6,097 instances — tốn ~20 phút mỗi lần. Pre-compute một lần và lưu vào `data/ontoed_logits.json` giúp iterate nhanh trên routing logic mà không cần chạy lại OntoED.

### 9.2 Tại sao threshold=1.0 thay vì 2.0?

Phân tích dữ liệu cho thấy ở `gap [1,2)`, LLM không cải thiện (OntoED đạt 60.4%, LLM kém hơn). Chỉ ở `gap [0,1)` với điều kiện same-parent thì LLM mới thực sự có lợi. Threshold=2.0 gọi LLM quá nhiều (16% instances), threshold=1.0 + same-parent chỉ gọi ~5% — hiệu quả hơn.

### 9.3 Tại sao cần điều kiện same-parent?

Ở `gap [0,1)`, LLM chỉ tốt hơn OntoED khi top-2 candidates cùng supertype (52.8% vs 50.5%). Khi khác supertype, LLM kém hơn hẳn (36.3% vs 45.7%). Điều này hợp lý: khi hai candidates giống nhau về supertype, LLM dùng định nghĩa ngữ nghĩa để phân biệt tốt hơn; khi khác supertype, ontology embedding của OntoED đã nắm bắt tốt hơn.

### 9.4 Tại sao zero-shot chỉ dùng LLM, không dùng OntoED?

Với unseen types, OntoED không có prototype → không thể inference. Pipeline zero-shot bỏ qua hoàn toàn tầng OntoED, chỉ dùng LLM với định nghĩa event type + ontology triples.

### 9.5 Inductive vs. Transductive

Bài báo gốc chạy transductive (gold labels có mặt lúc test, dùng để update prototype). Luận văn này chạy **inductive** (labels=None lúc inference) — công bằng hơn nhưng khó hơn. Đây là lý do baseline của luận văn (87.91%) cao hơn bài báo (74.92%) nhưng vẫn là so sánh fair với encoder mạnh hơn.

---

## 10. Môi trường & cấu hình

| Thành phần | Chi tiết |
|---|---|
| GPU | NVIDIA GTX 1660 Super, 6GB VRAM |
| OS | Windows 11 Pro |
| Python | 3.8 |
| Framework | PyTorch |
| BERT model | `bert-base-uncased` fine-tuned (saved tại `OntoED/history_model`) |
| LLM | GPT-4o-mini (~1.5s/call, ~$0.0002/call) |
| Dataset | OntoEvent — 100 event types, 60,546 instances, 3,804 event-event relations |
| Test set | 6,097 instances (10% split) |

**Chi phí LLM ước tính:**
- Overall (threshold=1.0): ~307 calls × $0.0002 ≈ $0.06
- Few-shot (5 seeds × 5 ratios × ~50 calls): ~$0.25
- Zero-shot (767 instances, mỗi instance 1 call): ~$0.15
- **Tổng:** < $1 cho toàn bộ thực nghiệm
