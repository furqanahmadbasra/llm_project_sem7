"""
Stage 4: LLM-as-a-Judge evaluator template.

1. Generates responses from a target model on 50+ curated bilingual prompts
   covering QA, summarization, and translation (`data/eval/bilingual_prompts.jsonl`).
2. Scores each response (1-5) for Fluency, Accuracy, Instruction Following, and
   Language Consistency using a judge LLM API (e.g., Gemini API via `JUDGE_API_KEY`).

Set `JUDGE_API_KEY` in `.env` or Colab Secrets (never commit keys!).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from dotenv import load_dotenv
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from configs.project_config import SYSTEM_PROMPT_BILINGUAL

JUDGE_RUBRIC = """You are an expert bilingual (Urdu-English) evaluator.
Score the assistant's response from 1 (very poor) to 5 (excellent) on:
- fluency: Grammar, naturalness, script quality
- accuracy: Factual correctness and completeness
- instruction_following: Addresses the requested task (QA / summarization / translation)
- language_consistency: Responds in the expected target language without unwanted code-switching

Return STRICT JSON only:
{"fluency": <1-5>, "accuracy": <1-5>, "instruction_following": <1-5>, "language_consistency": <1-5>, "notes": "<brief 1-sentence reason>"}

Task category: {category}
Expected language: {lang}
User prompt: {prompt}
Assistant response: {response}
"""


def generate_response(model, tokenizer, prompt: str, max_new_tokens: int = 256) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_BILINGUAL},
        {"role": "user", "content": prompt},
    ]
    if tokenizer.chat_template:
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        rendered = f"User: {prompt}\nAssistant:"
    inputs = tokenizer(rendered, return_tensors="pt").to(next(model.parameters()).device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_ids = out[0][inputs.input_ids.shape[1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def call_gemini_judge(prompt_text: str, model_name: str, api_key: str) -> dict:
    from google import genai

    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(model=model_name, contents=prompt_text)
    raw = (resp.text or "").strip().strip("`")
    if raw.startswith("json"):
        raw = raw[4:].strip()
    return json.loads(raw)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run LLM-as-a-Judge evaluation on bilingual prompts.")
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--judge-model", type=str, default=os.getenv("JUDGE_MODEL", "gemini-2.5-flash"))
    parser.add_argument("--skip-judge", action="store_true", help="Only generate responses, skip API judging")
    args = parser.parse_args()

    prompts = [json.loads(line) for line in args.prompts.read_text(encoding="utf-8").splitlines() if line.strip()]
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16,
        device_map="auto",
    )
    model.eval()

    api_key = os.getenv("JUDGE_API_KEY", "")
    results = []
    for item in tqdm(prompts, desc=f"Eval {args.model_path}"):
        response = generate_response(model, tokenizer, item["prompt"])
        entry = {**item, "response": response, "judge": None}
        if not args.skip_judge and api_key:
            rubric = JUDGE_RUBRIC.format(
                category=item.get("category", "qa"),
                lang=item.get("expected_lang", item.get("lang", "ur")),
                prompt=item["prompt"],
                response=response,
            )
            try:
                entry["judge"] = call_gemini_judge(rubric, args.judge_model, api_key)
            except Exception as e:
                entry["judge"] = {"error": str(e)}
        results.append(entry)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"model_path": args.model_path, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved evaluation results ({len(results)} prompts) to {args.out}")


if __name__ == "__main__":
    main()
