# CHANGELOG — Ontology-driven Prompt Generation for Event Detection

## Session: 2026-04-02 — Full Pipeline Implementation

### Tổng quan
Implement toàn bộ pipeline 5-module từ spec.md thành code chạy được.
Data preparation đã hoàn thành và được kiểm chứng.

---

### Môi trường & Dependencies

**Vấn đề phát hiện:**
- PyTorch 1.8.1 (có sẵn) không tương thích với transformers 4.46.3 do thiếu
  `torch.frombuffer` (cần bởi safetensors) và `torch.nn.utils.parametrizations`.
- Fix: upgrade lên **PyTorch 2.4.1+cpu**.
- torchaudio 0.8.1 và torchvision 0.9.1+cpu báo incompatible warning nhưng
  không ảnh hưởng pipeline này.

**Packages cần có:**
```
torch>=2.0.0
transformers>=4.38.0
scikit-learn>=1.3.0
numpy>=1.24.0
```

---

### Files mới tạo

#### `config.py`
File cấu hình trung tâm. Chứa tất cả paths, hyperparameters, và constants.
Quan trọng:
- `ENCODER_MODEL = "roberta-base"` — dùng cho Module 1
- `VERBALIZER_MODEL = "google/flan-t5-large"` — đổi sang `flan-t5-xl` cho full experiments
- `K_TRIPLES = 3`, `TOP_N_CANDIDATES = 10`

#### `src/utils.py`
Tiện ích dùng chung: `set_seed`, `compute_metrics`, `load_instances`,
`flatten_raw_dataset`, `sample_fewshot`, `get_device`.

**Fix bug data:** `trigger_pos` trong OntoEvent có hai dạng — list `[start, end]`
hoặc int scalar. Code xử lý cả hai:
```python
tp = inst["trigger_pos"]
inst["trigger_pos_start"] = tp[0] if isinstance(tp, list) else int(tp)
```
Số instance bị ảnh hưởng: 4,649 train / 581 val / 593 test.

#### `src/encoder.py` — Module 1: InstanceEncoder
- Model: RoBERTa-base (768d hidden)
- `encode(sentence, trigger_pos_start)` → `{cls_vec, trigger_vec}` mỗi cái tensor(768,)
- `encode_text(text)` → CLS vector cho text ngắn (dùng cho triple embedding)
- Map word index → first sub-token position để lấy đúng trigger representation

#### `src/ontology_query.py` — Module 2: AdaptiveOntologyQuery
- Pre-compute embedding cho tất cả triple tại init time (`_build_index`)
- `query(sentence_vec, event_type, k)` → top-K triples theo cosine similarity
- Filter triples liên quan đến event_type trước, rồi rank bằng similarity với câu

#### `src/verbalizer.py` — Module 3 (★ novelty chính)
Ba class:
- `TemplateVerbalizer` — template cứng cho 8 relation types (nhanh, deterministic)
- `LLMVerbalizer` — dùng Flan-T5, context-aware (chậm, cần GPU/RAM)
- `CachedVerbalizer` — wrap bất kỳ verbalizer, persist cache ra `cache/verbalized.json`
  bằng MD5 hash của `head|relation|tail|sentence`

#### `src/prompt_builder.py` — Module 4: PromptBuilder
- `build(sentence, trigger, event_type, verbalized_triples)` → full scoring prompt
- Đọc định nghĩa event type từ `data/ontology/event_definitions.json`

#### `src/scorer.py` — Module 5: CandidateFilter + LLMScorer
- `CandidateFilter`: prototype-based nearest-neighbour (mean trigger_vec per type)
  - `build_prototypes(instances, encoder)` — tính prototype từ training data
  - `filter(trigger_vec, top_n)` → top-N event type strings
  - `save/load` → `data/prototypes.pt`
- `LLMScorer`: dùng Flan-T5 generate text, parse float [0,1] từ output
  - Nhận pre-loaded model để share VRAM với LLMVerbalizer

#### `src/predictor.py` — OntologyPromptPredictor
Full inference pipeline:
```
encode → filter candidates → adaptive query → verbalize → build prompt → score → argmax
```
- `predict(sentence, trigger, trigger_pos_start)` → `{predicted, scores, candidates}`
- `predict_batch(instances)` → list of results

---

### Data files tạo ra

#### `data/processed/train.json` (48,403 instances)
#### `data/processed/val.json` (6,046 instances)
#### `data/processed/test.json` (6,097 instances)
Flat list. Mỗi instance có thêm field `trigger_pos_start: int`.
Tạo bởi `scripts/prepare_data.py`.

#### `data/ontology/triples.json` (551 type-level triples)
Format: `[[head_type, relation, tail_type], ...]`

Nguồn: `OntoEvent/event_relation.json` có 8 relation types:
- COSUPER, SUBSUPER, SUPERSUB → type-level pairs (str, str) — lấy trực tiếp
- BEFORE, AFTER, CAUSE, CAUSEDBY, EQUAL → instance-level pairs — extract event_type,
  deduplicate thành type-level

Note: spec.md nhắc tới 3,804 triples — đó là số instance-level pairs. Sau dedup
còn 551 unique type-level triples, phù hợp hơn cho ontology query.

Note: SUBSUPER triples có dạng `["Conflict.Attack", "SUBSUPER", "Conflict"]`
(supertype không có dot-notation, chỉ là "Conflict", "Life", v.v.)

#### `data/ontology/event_definitions.json`
Định nghĩa ngắn cho cả 100 event type theo format "Supertype.Subtype".
Viết tay, dùng cho PromptBuilder.

---

### Scripts

#### `scripts/prepare_data.py`
Đã chạy thành công. Tạo ra processed splits và triples.json.

#### `scripts/compute_prototypes.py`
Chưa chạy — encode 48K training instances (chậm, ~1-2 giờ trên CPU).
Phải chạy trước bất kỳ experiment nào.
Output: `data/prototypes.pt`

---

### Experiments

#### `experiments/run_overall.py`
Args: `--verbalizer [template|llm]`, `--k INT`, `--top-n INT`
Output: `results/overall_{verbalizer}_k{k}_top{top_n}.json`

#### `experiments/run_fewshot.py`
Ratios: [1%, 5%, 10%, 15%, 20%] × 5 seeds → mean ± std
Output: `results/fewshot_{verbalizer}.json`

#### `experiments/run_zeroshot.py`
Split 100 types → 80 train / 10 val / 10 test (seed=42, fixed)
Output: `results/zeroshot_{verbalizer}.json`

#### `experiments/run_ablation.py`
6 variants: full_llm, full_template, no_adaptive, no_ontology, k1, k5
Output: `results/ablation.json`
`no_adaptive` dùng RandomOntologyQuery thay vì cosine-ranked.
`no_ontology` trả về empty triple list.

---

### Thứ tự chạy experiments

```bash
# Bước 1 — đã xong
python scripts/prepare_data.py

# Bước 2 — chạy 1 lần (chậm trên CPU)
python scripts/compute_prototypes.py

# Bước 3 — Ours-Template (nhanh hơn vì không cần LLM verbalizer)
python experiments/run_overall.py --verbalizer template

# Bước 4 — Ours-LLM (cần RAM cho flan-t5-xl)
# Đổi VERBALIZER_MODEL trong config.py sang "google/flan-t5-xl" trước
python experiments/run_overall.py --verbalizer llm

# Bước 5 — Few-shot, zero-shot, ablation
python experiments/run_fewshot.py --verbalizer template
python experiments/run_fewshot.py --verbalizer llm
python experiments/run_zeroshot.py --verbalizer llm
python experiments/run_ablation.py
```

---

### Kết quả mong đợi (từ spec.md)

| Variant | micro_f1 mục tiêu |
|---|---|
| Ours-LLM (full) | ~75-77% |
| Ours-Template | ~72-74% |
| w/o Adaptive Query | ~73-75% |
| w/o Ontology | ~65-68% |
| OntoED (baseline) | ~74-75% |

---

---

## Session: 2026-04-03 — Gemini API Integration

### Thay đổi

**Vấn đề:** Flan-T5-XL cần 8GB VRAM, không khả thi trên CPU. Dùng Gemini API thay thế.

**`src/verbalizer.py`** — thêm class `GeminiVerbalizer`:
- Drop-in replacement cho LLMVerbalizer
- Gọi `google.generativeai` với `temperature=0.0, max_output_tokens=60`
- Đọc key từ `GEMINI_API_KEY` trong `.env`

**`src/scorer.py`** — thêm class `GeminiScorer`:
- Drop-in replacement cho LLMScorer
- Gọi Gemini với `max_output_tokens=10`, parse float [0,1] từ response

**`config.py`** — thêm `GEMINI_MODEL = "gemini-2.0-flash"`

**`experiments/run_overall.py`, `run_fewshot.py`, `run_zeroshot.py`, `run_ablation.py`**:
- Thêm `--verbalizer gemini` option
- Default đổi từ `"template"` sang `"gemini"`
- `run_ablation.py`: dùng Gemini thay Flan-T5 cho cả LLM và template variants

**`.env`** (gitignored):
```
GEMINI_API_KEY=your_api_key_here
```

**`.gitignore`** — thêm `.env`, `cache/`, `data/processed/`, `data/prototypes.pt`, `results/`

**`requirements.txt`** — thêm `google-generativeai>=0.7.0`, `python-dotenv>=1.0.0`

### Thứ tự chạy (cập nhật)

```bash
# Điền API key vào .env trước
echo "GEMINI_API_KEY=your_key" > .env

python scripts/prepare_data.py           # đã xong
python scripts/compute_prototypes.py     # chạy 1 lần (chậm)
python experiments/run_overall.py --verbalizer gemini   # Ours-Gemini (fast)
python experiments/run_overall.py --verbalizer template  # Ours-Template (no API)
```

---

## Session: 2026-04-03 — OpenAI GPT-5-nano Integration

### Thay đổi

**`src/verbalizer.py`** — thêm `OpenAIVerbalizer`:
- Dùng `openai` Python package (v2.2.0, compatible Python 3.8)
- `max_completion_tokens=1024` — GPT-5-nano là reasoning model, tiêu ~400 token nội bộ trước khi output
- Không set `temperature` (unsupported trên GPT-5-nano, chỉ hỗ trợ default=1)

**`src/scorer.py`** — thêm `OpenAIScorer`:
- `max_completion_tokens=2048` — cần đủ budget cho reasoning + output số
- Không set `temperature` (unsupported)
- Parse float từ response bằng regex `[01]?\.\d+|[01]`

**`src/prompt_builder.py`** — rút ngắn scoring prompt:
- Prompt cũ quá dài → model dùng hết reasoning budget, output rỗng
- Prompt mới ngắn gọn hơn, giữ đủ thông tin cần thiết

**`config.py`** — thêm `OPENAI_MODEL = "gpt-5-nano"`

**`.env`** — đổi từ `GEMINI_API_KEY` sang `OPENAI_API_KEY`

**`experiments/*.py` + `scripts/quick_test.py`**:
- Thêm `--verbalizer openai` option, default = openai
- `template` verbalizer giờ dùng `OpenAIScorer` cho scoring step

**`requirements.txt`** — thêm `openai>=1.0.0`

### Đặc điểm GPT-5-nano cần biết

| Tham số | Giá trị đúng |
|---|---|
| `temperature` | **Không hỗ trợ** (chỉ dùng default=1) |
| `max_tokens` | **Không hỗ trợ** — phải dùng `max_completion_tokens` |
| Reasoning tokens | ~400 token nội bộ trước khi output bất kỳ text nào |
| Budget tối thiểu cho scorer | **2048** completion tokens |
| Budget tối thiểu cho verbalizer | **1024** completion tokens |

### Kết quả quick test (n_train=200, n_test=20)

```
Accuracy  : 6/20 = 30%  (trước khi có Gemini: 25% với Flan-T5 scorer broken)
micro_f1  : 30.00
macro_f1  : 19.54
```

Scorer hoạt động đúng — phân biệt được score rõ ràng (ví dụ: `Crime.Robbery=1.00`, `Contact.Contact=0.00`).
Accuracy thấp do prototype yếu (chỉ 200 train instances cho 100 class).

---

### Những thứ chưa làm

- [ ] Chạy `compute_prototypes.py`
- [ ] Pre-compute LLM verbalizations cho toàn bộ dataset (cache)
- [ ] Implement ProtoNet baseline (`baselines/protonet.py`)
- [ ] Implement OntoED wrapper (`baselines/ontoed_wrapper.py`)
- [ ] Notebooks phân tích lỗi
- [ ] Đổi `VERBALIZER_MODEL` → `flan-t5-xl` cho full experiments
