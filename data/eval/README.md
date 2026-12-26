# Urdu–English benchmark

Use `bilingual_prompts.jsonl` for scoring and `benchmark/<category>.jsonl` for review. These files are generated locally. Keep the six examples in `bilingual_prompts_template.jsonl` and the 60 in `development.jsonl` for development only.

## Colab

Upload [the Stage 4 notebook](../../notebooks/04_evaluation_colab.ipynb) directly. It embeds the evaluation scripts, custom prompts and manifests. No Git push is needed. Choose a GPU and run the default smoke pass first. Keep the same mode and run label to resume. After generation, review mode works on CPU. The grading and publishing switches are independent and off by default.

If you change bundled project files, run `python scripts/sync_stage4_notebook.py` before sharing the notebook again. The snapshot test checks that the embedded copies match the checkout.

## Build

Use the project's virtual environment. Accept [FLORES+ access conditions](https://huggingface.co/datasets/openlanguagedata/flores_plus) with your Hugging Face account and configure a read token in HF_TOKEN or the local Hugging Face login. Run from the repository root.

```bash
python -m src.eval.build_benchmark --download
python -m unittest discover -s tests
```

The builder checks seven source files against the SHA-256 hashes in `sources.json`. Subsequent runs work offline without `--download`. Compare the generated file hash with the committed `benchmark_manifest.json` before comparing runs. Keep local caches, generated prompts and model outputs containing excerpts out of Git. Share the builder, original pairs and manifests. Check the source terms before sending text to an external judge.

## Composition

| Source | Rows | Selection |
|---|---:|---|
| Original pairs in original_pairs.psv | 180 | 40 factual QA and 140 extended tasks |
| [Belebele](https://huggingface.co/datasets/facebook/belebele) | 40 | 20 test questions matched by URL and question number, 15 Urdu script and 5 Roman Urdu counterparts |
| [XL-Sum](https://github.com/csebuetnlp/xl-sum) | 40 | 20 English and 20 Urdu test articles with titles, each 100–230 body words, BBC reference summaries |
| [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) | 40 | 40 devtest sentence IDs aligned across languages, 20 each direction, distinct URLs excluding selected Belebele sources |

Credit Belebele to Bandarkar et al. and XL-Sum to Hasan et al. FLORES+ is maintained by the Open Language Data Initiative. See the linked sources for attribution and terms. Belebele and FLORES+ use CC BY-SA 4.0. XL-Sum is for noncommercial research under CC BY-NC-SA 4.0. The benchmark adds task instructions, formatting, source IDs and metadata.

## Reading the rows

- Input groups are en/Latn (150), ur/Arab (120) and ur/Latn (30 Roman Urdu). Each category splits evenly by language. Roman Urdu is included within Urdu. Roman prompts request Roman output. Allow variant spelling, names and explicit code-switching. Translation reverses language and uses Urdu script for the Urdu side.
- Primary tasks are QA, reading comprehension, summarization and translation. The extended tasks cover logic, math, instruction following, uncertainty, critique, creativity, language consistency and culture.
- Use the 105 non-null pair IDs for matched comparisons. Five custom language-specific adaptations, independent articles and distinct translation examples remain unpaired. The Roman Urdu and Urdu-script subsets contain different tasks. Their score difference does not isolate script effects.
- Difficulty (75 easy, 150 medium, 75 hard) is a planning label. Original tasks use editorial judgments. Dataset examples use relative passage or sentence length within the sample. These are not measured difficulty ratings.
- Give the evaluated model only the prompt. References are answer keys or bilingual grading guidance. XL-Sum references may mention details omitted from the article. Judge fidelity against the supplied article first. Numeric and multiple-choice items also have an expected_value. The evaluation_method field describes planned supplementary metrics.
- The builder checks exact prompt and ID overlap with the development sets. Rebuilding also checks the reviewed SHA-256 before writing. Use `--update-manifest` only for an intentional benchmark revision.

## Review and contamination checks

The review replaced 18 FLORES+ pairs with alternative devtest pairs after finding mistranslations, omissions and malformed language. It also replaced five Urdu XL-Sum articles with exact phrase matches in the raw Assignment 1 training corpus. Some matched phrases were generic reporting language. A shared phrase alone cannot establish memorization. The final local raw scan found zero matches for 12,727 distinct strings (12 consecutive whitespace-separated words, or the whole shorter passage, joined with spaces). This literal scan can miss punctuation and spacing changes.

Run the normalized check from the project root with the actual Stage 1 processed files, or run the benchmark cells in notebook 04 against the mounted shared Drive.

```bash
python -m src.eval.audit_benchmark --data-dir qalam_data
```

This verifies the Stage 1 SHA-256 for `cpt/cpt_main_ur75_en25_50m.jsonl` and `sft/sft_train.jsonl`. It scans development prompts, CPT text and SFT user and assistant messages for contiguous 12-word sequences or entire shorter questions. It folds case, punctuation, Urdu/Arabic digits, common letter variants and diacritics. It compares reading passages and questions, news bodies and summaries, translation inputs and targets, and the other questions without boilerplate Roman Urdu instructions. It does not detect paraphrases, assess upstream Qwen training exposure, or replace a bilingual human review.

Missing or altered training files or potential matches make the check fail. Review the first matching line per benchmark item and field in `stage4/results/overlap.json` (in Colab, the run folder). Rerun the audit after any revision.

The frozen 300-prompt benchmark (`8df1468cd370`, SHA-256 prefix) passed the local audit. Both training files matched the Stage 1 checksums. The scan found zero matching items across 53,772 CPT documents, 28,500 SFT conversations and 66 development prompts.

## Smoke test

```bash
python -m src.eval.eval_llm_judge \
  --model-path checkpoints/qalam_cpt_sft/merged \
  --prompts data/eval/bilingual_prompts_template.jsonl \
  --out stage4/experiments/qalam_smoke_256.json --skip-judge
```

Use a fresh output path for each model and prompt set. Resume with the same arguments. Grading sends answers and prompt material to Gemini and consumes quota. In Colab, set the HF_TOKEN secret before enabling benchmark mode. Live grading remains off by default.

## Turn endings

All six Qalam smoke-test generations ended with sentence punctuation, one stray token, a newline (198) and `<|endoftext|>` (151643). The stray token was `FilterWhere` (83699) three times, `핮` (151450) twice and an incomplete byte (128) once. Direct SFT also produced ` norge` (65922). None of those four strings occurred in the 28,500 assistant training answers. A stop list containing both ChatML end IDs cannot prevent text emitted before either stop.

We replayed each Qalam prompt and its generated answer up to the stray token on CPU in float32. On all six prefixes, the original stray token was the most probable next token, with probability below 0.001. The intended `<|im_end|>` (151645) had at least half that probability but ranked 229–443. On the same prefixes, official Instruct ranked it first in five cases. This is a controlled prefix probe, not a comparison of independent completions.

The merged Qalam and Direct SFT models retain the base model's tied input/output boundary vectors. In each, 2,256 vocabulary rows including the end token itself have cosine similarity above 0.9999 to the end vector. In official Instruct only that row passes. Frozen embeddings are a plausible contributor. Establishing causality would require a controlled training comparison.

The Gradio demo prefers `<|im_end|>` when the start and end embeddings have cosine similarity above 0.9999, the top probability is below 0.001 and the end token has at least half the top probability. These thresholds came from the six development examples. They may cut off an uncertain continuation or miss other artifacts. Pass `--raw-endings` to disable this behavior.

Benchmark generation never uses the demo heuristic. New runs store `raw_response`, `token_ids`, uncorrected visible `response` for Gemini, and a separate `display_response` with only the four known single-token suffixes removed after sentence punctuation and before the exact newline/end sequence. The optional `trailing_artifact_id` is a conservative flag, not a count of every possible malformed ending.
