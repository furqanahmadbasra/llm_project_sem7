"""
Shared configuration for Qalam-0.5B (Bilingual Urdu-English Qwen2.5-0.5B).
Paths default to locations relative to the repository; pass CLI overrides as needed.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Hugging Face Model IDs
# ---------------------------------------------------------------------------
BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B"
INSTRUCT_BASELINE_ID = "Qwen/Qwen2.5-0.5B-Instruct"

HF_USERNAME = "furqanahmadbasra"
HF_CPT_REPO = f"{HF_USERNAME}/qalam-0.5b-cpt"
HF_SFT_REPO = f"{HF_USERNAME}/qalam-0.5b-sft"
HF_DIRECT_SFT_REPO = f"{HF_USERNAME}/qalam-0.5b-direct-sft"
HF_DATASET_REPO = f"{HF_USERNAME}/qalam-0.5b-data"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42

# ---------------------------------------------------------------------------
# Stage 1: Data Sources & Paths
# ---------------------------------------------------------------------------
# Defaults are rooted at the repository so commands work from any working directory.
LOCAL_A1_PROCESSED_DIR = PROJECT_ROOT / "data" / "text_data"
LOCAL_QALAM_DATA_DIR = PROJECT_ROOT / "qalam_data"

# English replay buffer (clean, educational/reasoning-rich web text)
EN_DATASET_NAME = "HuggingFaceFW/fineweb-edu"
EN_DATASET_CONFIG = "sample-10BT"
EN_DATASET_SPLIT = "train"

# Default CPT token budgets (measured with Qwen/Qwen2.5-0.5B tokenizer!)
UR_TRAIN_POOL_TOKENS = 50_000_000   # 50M Urdu tokens saved in reusable pool
EN_TRAIN_POOL_TOKENS = 25_000_000   # 25M English tokens saved in reusable pool
VAL_UR_TOKENS = 500_000             # 500K Urdu tokens (from A1 val.txt)
VAL_EN_TOKENS = 500_000             # 500K English tokens (disjoint from EN train pool)
TEST_UR_TOKENS = 500_000            # 500K Urdu tokens (from A1 test.txt)

# Experiment 1: fixed total tokens across Urdu/English ratio ablations
EXP1_TOTAL_TOKENS = 15_000_000
EXP1_RATIOS = [
    ("exp1_ur100_en0_15m", 1.00, 0.00),
    ("exp1_ur75_en25_15m", 0.75, 0.25),
    ("exp1_ur50_en50_15m", 0.50, 0.50),
]

# Main CPT mix (inside required 20-30% English replay buffer)
MAIN_CPT_NAME = "cpt_main_ur75_en25_50m"
MAIN_CPT_TOTAL_TOKENS = 50_000_000
MAIN_CPT_UR_RATIO = 0.75
MAIN_CPT_EN_RATIO = 0.25

# Document delimiter used in Assignment 1 processed corpus
A1_DOC_DELIMITER = "<|endoftext|>"

# ---------------------------------------------------------------------------
# Stage 2 & 3: Chat Template & Default Training Hyperparameters
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_BILINGUAL = (
    "You are Qalam, a helpful bilingual AI assistant fluent in both Urdu and English. "
    "Always reply in the same language the user writes in unless asked to translate."
)

DEFAULT_LORA_CONFIG = {
    "r": 32,
    "lora_alpha": 64,
    "lora_dropout": 0.05,
    "target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
}
