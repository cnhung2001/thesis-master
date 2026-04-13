# CONTEXT & ROLE

You are a senior NLP/ML engineer helping me implement my Master's thesis experiment.

**Thesis topic:** Developing an Automatic Prompt Generation Method from Event Ontology for Multilingual Low-Resource Event Detection.

**Base paper:** OntoED (Deng et al., 2022) — Low-resource Event Detection with Ontology Embedding.

**My approach (different from OntoED):** Instead of ontology embedding + fine-tuning, I use ontology knowledge to automatically generate prompts that guide an LLM (Gemini API) to classify events. No fine-tuning required.

---

# CURRENT STATE

## What's already implemented (working code):

### `ontology_graph.py`
- Builds a NetworkX DiGraph from OntoEvent relations (74 nodes, 43 edges)
- Relations: BEFORE, AFTER, CAUSE, CAUSEDBY, EQUAL
- `get_semantic_profile(event_type, max_triples)` → returns relevant triples
- `naturalize_triples(triples, lang)` → converts triples to natural language (EN + VI)

### `data_loader.py`
- `load_synthetic_dataset()` → 50 synthetic samples across 5 event types
- `load_ontoevent_subset(data_path)` → loads real OntoEvent JSON
- `split_dataset()`, `get_fewshot_examples()`
- POC_EVENT_TYPES = ["Arrest", "Attack", "Marry", "Elect", "Death"]

### `classifier.py`
- `build_baseline_prompt(text, candidate_type, lang)` → no ontology context
- `build_ontology_prompt(text, candidate_type, G, lang, max_triples, fewshot_examples)` → with ontology context
- `GeminiClassifier` → calls Gemini API, parses JSON score response
- `EventClassifier.classify(text)` → scores all candidate types, returns best
- `EventClassifier.classify_batch(samples)` → batch processing with logging

### `evaluate.py`
- `compute_metrics(results, event_types)` → Macro P/R, Micro F1, per-class breakdown
- `print_results_table()`, `print_comparison_table(baseline, ontology)`
- `save_results()` → CSV + JSON output
- `generate_report_text()` → markdown report

### `run_experiment.py`
- 3 experiment settings: zero_shot, few_shot_3, zero_shot_vi
- Full pipeline: load data → baseline → ontology → evaluate → save
- CLI args: --api_key, --data_path, --setting, --max_samples, --quick_test

## Preliminary results (synthetic data, 30 samples):
| Setting | Baseline F1 | Our Method F1 | Δ |
|---|---|---|---|
| Zero-shot EN | 43.2% | 54.7% | +11.5% |
| 3-shot EN | 55.1% | 64.3% | +9.2% |
| Zero-shot VI | 31.8% | 42.5% | +10.7% |

---

# ONTOLOGY DATA

## Event-Event Relations available (from OntoEvent Appendix C):
- **BEFORE:** Start-Position→End-Position, Arrest→Prison, Convict→Sentence, Sue→Criminal-Investigation, Criminal-Investigation→Legal-Rulings, Acquit→Pardon, Marry→Divorce, Be-Born→Name-Conferral, Nominate→Elect, Convict→Execute, Convict→Fine, Sentence→Release-Parole, Commerce-Sell→Commerce-Buy, Confronting-Problem→Resolve-Problem
- **AFTER:** Arriving→Transport-Artifact/Departing/Transport-Person, End-Org→Start-Org, Death→Be-Born, Cure→Bodily-Harm, Process-End→Process-Start, Appeal→Sue, Escaping→Besieging
- **CAUSE:** Causation→Influence, Catastrophe→Damaging, Attack→Bodily-Harm, Killing→Death
- **CAUSEDBY:** Arrest→Kidnapping/Robbery/Theft/Attack/Killing
- **EQUAL:** Commerce-Pay↔Commerce-Buy, Declare-Bankruptcy↔End-Org, Damaging↔Destroying, Cure↔Recovering, Protest↔Attack

## Full event type hierarchy (13 supertypes, 100 subtypes):
Business, Conflict, Contact, Crime, Justice, Life, Movement, Natural-Disaster, Personnel, Process, Transaction, Cause-Effect, Commerce

---

# DEVELOPMENT ROADMAP

## PHASE 1 — Scale up experiment (PRIORITY: HIGH)
Goal: Run on real OntoEvent data, get credible F1 numbers for thesis.

### Tasks:
1. **Download & parse OntoEvent dataset**
   - Repo: https://github.com/231sm/Reasoning_In_EE
   - File: `data/OntoEvent/OntoEvent_doc_train.json` and `_test.json`
   - Parse format: list of docs, each with `tokens` and `event_mentions`
   - Target: load all 100 subtypes, not just 5

2. **Expand to all 100 event types**
   - Current POC uses only 5 types
   - Need candidate pre-filtering (top-K by supertype or keyword match) to avoid 100 API calls per sample
   - Implement `prefilter_candidates(text, all_types, top_k=10)` using TF-IDF or BM25

3. **Batch experiment with cost control**
   - Estimate: 1000 samples × 10 candidates × 2 modes = 20,000 API calls
   - Add caching layer: save (text, candidate, mode) → score to avoid re-calling
   - Add cost tracker: count API calls, estimate $ spent

## PHASE 2 — Improve knowledge selector (PRIORITY: HIGH)
Goal: Select MORE RELEVANT triples for each input text, not just top-K by priority order.

### Tasks:
1. **Implement embedding-based selector**
   - Use `sentence-transformers` (paraphrase-multilingual-MiniLM-L12-v2) — runs on 4GB GPU
   - Encode input text + each triple description
   - Select triples with highest cosine similarity to input

2. **Ablation study: selector variants**
   - Variant A: Random selection
   - Variant B: Priority-order (current implementation)
   - Variant C: TF-IDF similarity
   - Variant D: Embedding similarity
   - Compare F1 across variants → proves selector matters

## PHASE 3 — Cross-lingual experiment (PRIORITY: MEDIUM)
Goal: Prove the method works on Vietnamese without Vietnamese training data.

### Tasks:
1. **Prepare Vietnamese test set**
   - Translate OntoEvent test samples (English → Vietnamese) using Google Translate API or `deep_translator`
   - Human verify 50 random samples for quality check
   - Save as `data/ontoevent_vi_test.json`

2. **Run zero-shot cross-lingual experiment**
   - Train/calibrate on English data only
   - Test on Vietnamese translated data
   - Compare with: baseline LLM (no ontology) on VI

3. **Template localization**
   - Current VI templates are direct translations
   - Improve naturalness: native Vietnamese expressions for event relations
   - Test if better templates improve VI F1

## PHASE 4 — Correlation inference (PRIORITY: LOW)
Goal: Enrich ontology with inferred relations (like OntoED Section 3.5).

### Tasks:
1. **Implement transitivity rules**
   - If A→BEFORE→B and B→BEFORE→C, then add A→BEFORE→C
   - If A→CAUSE→B, then add A→BEFORE→B (subObjectProperty rule)
2. **Measure impact on F1** via ablation

## PHASE 5 — Full evaluation & thesis writing (PRIORITY: HIGH after Phase 1-2)

### Experiment protocol (follow OntoED):
- **Overall:** 80/10/10 split, all 100 event types, full data
- **Few-shot:** sample 1%, 5%, 10%, 15%, 20% of training data, 5 runs each, report mean ± std
- **Zero-shot:** no event instance data, only event type knowledge
- **Zero-shot cross-lingual:** train EN, test VI

### Baselines to compare against:
| Model | Type | Expected F1 (zero-shot) |
|---|---|---|
| ZSEE (Huang 2018) | Zero-shot ED | 43.02% |
| OntoED (Deng 2022) | Ontology embedding | 43.06% |
| Naive LLM (no ontology) | Our baseline | ~40% |
| **Our method** | Ontology prompting | Target: >45% |

### Metrics (same as OntoED):
- Macro Precision, Macro Recall
- **Micro F1** (primary metric)
- Per-class F1 for error analysis

---

# TECHNICAL CONSTRAINTS

- **GPU:** Local 4GB VRAM → only small models (sentence-transformers OK, no 7B+ LLM)
- **LLM:** Gemini API (gemini-1.5-flash for cost, gemini-1.5-pro for quality)
- **Full-scale compute:** Will rent GPU (Vast.ai or Colab Pro) for full 60k sample runs
- **Timeline:** 2 months remaining (April–June 2026)
- **Languages:** English (primary) + Vietnamese (cross-lingual test)

---

# HOW TO USE THIS FILE

When I give you a task, use this file as context. Example prompts:

- "Implement Phase 1 Task 2: expand to all 100 event types with candidate pre-filtering"
- "Implement Phase 2: embedding-based knowledge selector using sentence-transformers"
- "Add caching layer to classifier.py to avoid redundant API calls"
- "Implement the Vietnamese test set preparation pipeline"
- "Write the ablation study experiment comparing all 4 selector variants"
- "Add correlation inference (transitivity rules) to ontology_graph.py"
- "Generate the full evaluation table comparing our method vs OntoED baselines"

Always:
1. Write complete, runnable Python code
2. Keep backward compatibility with existing modules
3. Add CLI arguments for easy experimentation
4. Save results to timestamped directories under `./results/`
5. Print progress and estimated cost during runs

---

# FILE STRUCTURE

```
ontoed_poc/
├── ontology_graph.py       # ✅ Done — Knowledge graph + naturalization
├── data_loader.py          # ✅ Done — Synthetic + real data loading
├── classifier.py           # ✅ Done — Prompt builder + Gemini API
├── evaluate.py             # ✅ Done — Metrics + comparison tables
├── run_experiment.py       # ✅ Done — Main experiment runner
├── knowledge_selector.py   # 🔜 Phase 2 — Embedding-based selector
├── data_prep_vi.py         # 🔜 Phase 3 — Vietnamese dataset prep
├── correlation_inference.py# 🔜 Phase 4 — Ontology enrichment
├── requirements.txt        # ✅ Done
├── data/
│   ├── OntoEvent_doc_train.json  # Download from GitHub
│   ├── OntoEvent_doc_test.json
│   └── ontoevent_vi_test.json    # 🔜 Phase 3
└── results/
    └── {timestamp}/
        ├── summary.json
        ├── *_predictions.csv
        ├── *_metrics.json
        └── *_report.md
```

---

# QUICK START COMMANDS

```bash
# Install dependencies
pip install google-generativeai scikit-learn networkx pandas sentence-transformers deep-translator

# Quick test (5 samples, verify API works)
python run_experiment.py --api_key YOUR_GEMINI_KEY --quick_test --setting zero_shot

# Full PoC on synthetic data
python run_experiment.py --api_key YOUR_GEMINI_KEY --max_samples 30 --setting all

# Full run on real OntoEvent data (after download)
python run_experiment.py \
    --api_key YOUR_GEMINI_KEY \
    --data_path ./data/OntoEvent_doc_train.json \
    --max_samples 100 \
    --setting all
```
