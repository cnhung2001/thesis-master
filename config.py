"""Central configuration for Ontology-driven Prompt Generation pipeline."""
import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
ONTOEVENT_DIR = os.path.join(BASE_DIR, "OntoEvent")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
ONTOLOGY_DIR = os.path.join(DATA_DIR, "ontology")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

RAW_TRAIN = os.path.join(ONTOEVENT_DIR, "event_dict_train_data.json")
RAW_VAL   = os.path.join(ONTOEVENT_DIR, "event_dict_valid_data.json")
RAW_TEST  = os.path.join(ONTOEVENT_DIR, "event_dict_test_data.json")
RAW_REL   = os.path.join(ONTOEVENT_DIR, "event_relation.json")

TRIPLES_PATH     = os.path.join(ONTOLOGY_DIR, "triples.json")
DEFINITIONS_PATH = os.path.join(ONTOLOGY_DIR, "event_definitions.json")
PROTOTYPES_PATH  = os.path.join(DATA_DIR, "prototypes.pt")

VERBALIZE_CACHE     = os.path.join(CACHE_DIR, "verbalized.json")
VERBALIZE_CACHE_VI  = os.path.join(CACHE_DIR, "verbalized_vi.json")

# Vietnamese cross-lingual
VI_DEFINITIONS_PATH = os.path.join(ONTOLOGY_DIR, "event_definitions_vi.json")
VI_TEST_PATH        = os.path.join(PROCESSED_DIR, "test_vi.json")

# Model — fine-tuned BERT from OntoED training
ENCODER_MODEL    = os.path.join(BASE_DIR, "OntoED", "history_model")
MAX_SEQ_LENGTH   = 128
VERBALIZER_MODEL = "gpt-5-nano"

# Gemini API (alternative to local Flan-T5 — no GPU needed)
GEMINI_MODEL = "gemini-2.0-flash"

# OpenAI API
OPENAI_MODEL = "gpt-4o-mini"   # model ID used in API calls
# API key loaded from .env: OPENAI_API_KEY=sk-...

# Retrieval
K_TRIPLES        = 5
TOP_N_CANDIDATES = 10

# Training / evaluation
BATCH_SIZE  = 32
RANDOM_SEED = 42

# Few-shot
FEWSHOT_RATIOS = [0.01, 0.05, 0.10, 0.15, 0.20]
FEWSHOT_SEEDS  = [42, 123, 456, 789, 2024]

# Zero-shot split (fixed seed for reproducibility)
ZEROSHOT_SEED       = 42
ZEROSHOT_TRAIN_N    = 80   # event types for training
ZEROSHOT_VAL_N      = 10
ZEROSHOT_TEST_N     = 10
