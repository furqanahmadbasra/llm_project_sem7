"""Model registry, curated bilingual prompts, and verified benchmark tables for Qalam-0.5B."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from configs.project_config import (
    BASE_MODEL_ID,
    HF_CPT_REPO,
    HF_DIRECT_SFT_REPO,
    HF_SFT_REPO,
    INSTRUCT_BASELINE_ID,
    PROJECT_ROOT,
    SYSTEM_PROMPT_BILINGUAL,
)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    repo_id: str
    short_note: str
    hf_url: str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "qalam_sft": ModelSpec(
        key="qalam_sft",
        label="Qalam-0.5B (CPT + SFT)",
        repo_id=HF_SFT_REPO,
        short_note="Main bilingual model — 50M CPT (75/25 UR/EN) + 28.5K ChatML SFT",
        hf_url=f"https://huggingface.co/{HF_SFT_REPO}",
    ),
    "direct_sft": ModelSpec(
        key="direct_sft",
        label="Direct SFT (No CPT)",
        repo_id=HF_DIRECT_SFT_REPO,
        short_note="Experiment 2 ablation — identical SFT directly on Qwen2.5-0.5B",
        hf_url=f"https://huggingface.co/{HF_DIRECT_SFT_REPO}",
    ),
    "instruct": ModelSpec(
        key="instruct",
        label="Qwen2.5-0.5B-Instruct",
        repo_id=INSTRUCT_BASELINE_ID,
        short_note="Official Qwen instruction-tuned baseline",
        hf_url=f"https://huggingface.co/{INSTRUCT_BASELINE_ID}",
    ),
    "base": ModelSpec(
        key="base",
        label="Qwen2.5-0.5B (Base)",
        repo_id=BASE_MODEL_ID,
        short_note="Original pre-trained base model before adaptation",
        hf_url=f"https://huggingface.co/{BASE_MODEL_ID}",
    ),
}

CPT_MODEL_URL = f"https://huggingface.co/{HF_CPT_REPO}"
DEFAULT_SYSTEM_PROMPT = SYSTEM_PROMPT_BILINGUAL

# Realistic bilingual prompts grounded in our Stage 4 QA, Summarization & Translation tasks
STARTER_PROMPTS: list[tuple[str, str]] = [
    (
        "Urdu summary",
        "درج ذیل عبارت کا ایک جملے میں خلاصہ کریں۔\n"
        "کتب خانہ پہلے پانچ بجے بند ہوتا تھا۔ پیر سے امتحانات کے دوران پیر تا جمعہ یہ رات آٹھ بجے تک کھلا رہے گا۔ "
        "ہفتے اور اتوار کے اوقات نہیں بدلیں گے۔",
    ),
    (
        "Urdu to English",
        "مندرجہ ذیل جملے کا درست انگریزی میں ترجمہ کریں:\nمحنت کامیابی کی کنجی ہے۔",
    ),
    (
        "English to Urdu",
        "Translate into natural Urdu: Learning a new language opens doors to new cultures and ideas.",
    ),
    (
        "English summary",
        "Summarize the following in one sentence:\n"
        "Compact open-weight language models under 1B parameters offer fast inference and low hardware costs, "
        "making them practical for local and edge deployment after targeted adaptation.",
    ),
    (
        "English QA",
        "Which province of Pakistan is Lahore in, and why is it historically significant?",
    ),
    (
        "Urdu QA",
        "پاکستان میں زراعت کی اہمیت پر دو مختصر جملے لکھیں۔",
    ),
]

COMPARE_PRESETS: list[tuple[str, str]] = [
    (
        "Urdu summary (Instruct often breaks into English)",
        "درج ذیل عبارت کا ایک جملے میں خلاصہ کریں۔\n"
        "کتب خانہ پہلے پانچ بجے بند ہوتا تھا۔ پیر سے امتحانات کے دوران پیر تا جمعہ یہ رات آٹھ بجے تک کھلا رہے گا۔ "
        "ہفتے اور اتوار کے اوقات نہیں بدلیں گے۔",
    ),
    (
        "Urdu to English translation (CPT vocabulary test)",
        "انگریزی میں ترجمہ کریں۔ صبح کی پہلی ریل گاڑی وقت پر پہنچی۔",
    ),
    (
        "English to Urdu translation (Instruct often switches to Persian)",
        "Translate into Urdu: Learning a new language opens doors to new cultures and ideas.",
    ),
    (
        "English retention check (Zero catastrophic forgetting)",
        "Summarize the passage in one sentence: The library used to close at five. "
        "Starting Monday it will stay open until eight on weekdays during exams. Weekend hours will stay the same.",
    ),
]

TASKS_CHART_CANDIDATES = [
    PROJECT_ROOT / "outputs" / "plots" / "stage4_tasks.png",
    PROJECT_ROOT / "notebooks" / "runned_stages_all"
    / "development_final_dev_60_20261226T195455824145Z_llm_judge" / "tasks.png",
]


def find_tasks_chart() -> str | None:
    for path in TASKS_CHART_CANDIDATES:
        if path.is_file():
            return str(path)
    return None
