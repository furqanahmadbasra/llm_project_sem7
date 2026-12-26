"""Held-out perplexity and graded development results."""

from __future__ import annotations

import csv
from html import escape

import gradio as gr

from app.config import find_tasks_chart
from configs.project_config import PROJECT_ROOT


PERPLEXITY = (
    ("Qwen2.5-0.5B", "12.602", "12.202", "13.453", "Original base"),
    ("Qwen2.5-0.5B-Instruct", "13.655", "13.191", "14.513", "Official baseline"),
    ("100% Urdu", "5.347", "5.382", "14.627", "15M-token CPT experiment"),
    ("75% Urdu / 25% English", "5.591", "5.630", "13.461", "15M-token CPT experiment"),
    ("50% Urdu / 50% English", "5.934", "5.964", "13.342", "15M-token CPT experiment"),
    ("Main CPT", "4.412", "4.482", "13.702", "50M tokens, 75% Urdu / 25% English"),
    ("Direct SFT", "9.999", "9.604", "14.573", "Retrained without CPT"),
    ("Qalam-0.5B", "5.496", "5.490", "14.818", "Retrained CPT + SFT"),
)

DEVELOPMENT = (
    ("Qwen2.5-0.5B", "1.933", "1.483", "1.317", "2.550", "1.333", "2.308", "1.821"),
    ("Qwen2.5-0.5B-Instruct", "3.050", "1.950", "2.283", "3.767", "1.442", "4.083", "2.763"),
    ("Direct SFT", "4.250", "2.500", "2.517", "4.850", "2.908", "4.150", "3.529"),
    ("Qalam-0.5B", "4.083", "2.300", "2.483", "4.717", "2.675", "4.117", "3.396"),
)


def _table(label: str, columns: tuple[str, ...], rows: tuple[tuple[str, ...], ...]) -> str:
    headers = "".join(f'<th scope="col">{escape(name)}</th>' for name in columns)
    body = "".join(
        f'<tr><th scope="row">{escape(name)}</th>'
        + "".join(f"<td>{escape(value)}</td>" for value in values)
        + "</tr>"
        for name, *values in rows
    )
    return (
        f'<div class="qalam-table" role="region" aria-label="{escape(label)}" tabindex="0">'
        f"<table><thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def _task_chart() -> str | None:
    path = PROJECT_ROOT / "outputs" / "metrics" / "stage4_dev60_by_category.csv"
    if not path.is_file():
        return None

    labels = {"base": "Base", "instruct": "Instruct", "direct_sft": "Direct SFT", "cpt_sft": "Qalam"}
    tasks = {"qa": "Question answering", "summarization": "Summarization", "translation": "Translation"}
    with path.open(encoding="utf-8-sig", newline="") as source:
        scores = {(row["category"], row["model"]): float(row["mean"]) for row in csv.DictReader(source)}
    if not all((task, model) in scores for task in tasks for model in labels):
        return None

    sections = []
    for task, title in tasks.items():
        bars = []
        for model, name in labels.items():
            value = scores[task, model]
            bars.append(
                f'<div class="qalam-score-row" data-model="{model}"><span>{name}</span>'
                f'<meter min="0" max="5" value="{value}" aria-hidden="true"></meter>'
                f'<strong aria-label="{value:.2f} out of 5">{value:.2f}</strong></div>'
            )
        sections.append(f"<div><h4>{title}</h4>{''.join(bars)}</div>")
    return '<div class="qalam-score-chart">' + "".join(sections) + "</div>"


def build_benchmark_tab() -> None:
    gr.Markdown(
        "## Evaluation\nHeld-out text prediction and graded Urdu–English answers.",
        elem_classes=["qalam-heading"],
    )

    with gr.Column(min_width=0, elem_classes=["qalam-panel", "qalam-bench-panel"]):
        gr.Markdown("### Held-out perplexity\nLower scores indicate better text prediction.")
        gr.HTML(
            _table("Held-out perplexity", ("Model", "Urdu validation", "Urdu test", "English validation", "Run"), PERPLEXITY),
            container=False,
        )

    with gr.Column(min_width=0, elem_classes=["qalam-panel", "qalam-bench-panel"]):
        gr.Markdown(
            "### LLM-as-a-Judge\n"
            "Post-fix development results · 60 prompts per model · 1–5 scale · GPT-OSS 120B. "
            "Urdu and English columns are grouped by expected reply language."
        )
        gr.HTML(
            _table(
                "Graded development scores",
                ("Model", "Fluency", "Accuracy", "Instruction", "Language", "Urdu", "English", "Overall"),
                DEVELOPMENT,
            ),
            container=False,
        )
        gr.Markdown(
            "Direct SFT led overall on this set. Qalam led on translation (3.075/5). "
            "Neither retrained model produced a known stray ending. One Qalam reply reached the token limit.",
            elem_classes=["qalam-note"],
        )
        chart = _task_chart()
        chart_path = find_tasks_chart()
        if chart:
            gr.Markdown("#### Score by task", elem_classes=["qalam-chart-title"])
            gr.HTML(chart, container=False)
            if chart_path:
                with gr.Row(elem_classes=["qalam-actions"]):
                    gr.DownloadButton("Download task chart", value=chart_path)
        elif chart_path:
            gr.Image(value=chart_path, label="Score by task", interactive=False, show_download_button=True)
