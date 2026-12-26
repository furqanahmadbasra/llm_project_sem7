"""Custom Gradio theme and CSS loader for Qalam-0.5B (consistent across OS light & dark modes)."""

from __future__ import annotations

from pathlib import Path
import gradio as gr


def load_css() -> str:
    css_path = Path(__file__).resolve().parent / "styles.css"
    return css_path.read_text(encoding="utf-8")


def build_theme() -> gr.Theme:
    emerald = gr.themes.Color(
        c50="#eef8f4",
        c100="#d5efe5",
        c200="#addfcd",
        c300="#79c8ae",
        c400="#43ab8c",
        c500="#1d8a6b",
        c600="#0f6b50",
        c700="#0b533d",
        c800="#0a4232",
        c900="#083629",
        c950="#041f18",
    )
    return gr.themes.Base(
        primary_hue=emerald,
        neutral_hue="slate",
        radius_size=gr.themes.sizes.radius_sm,
        font=[gr.themes.Font("Plus Jakarta Sans"), gr.themes.Font("Noto Naskh Arabic"), gr.themes.Font("sans-serif")],
        font_mono=[gr.themes.Font("JetBrains Mono"), gr.themes.Font("monospace")],
    ).set(
        # Lock BOTH light and dark Gradio tokens to our crisp Lahore Ink & Paper palette
        # so OS dark mode never creates dark-navy blocks or white-on-white text.
        body_background_fill="#f7f9f8",
        body_background_fill_dark="#f7f9f8",
        body_text_color="#12201c",
        body_text_color_dark="#12201c",
        body_text_color_subdued="#52645e",
        body_text_color_subdued_dark="#52645e",
        background_fill_primary="#ffffff",
        background_fill_primary_dark="#ffffff",
        background_fill_secondary="#edf2f0",
        background_fill_secondary_dark="#edf2f0",
        panel_background_fill="#ffffff",
        panel_background_fill_dark="#ffffff",
        panel_border_color="#d7e2dd",
        panel_border_color_dark="#d7e2dd",
        block_background_fill="#ffffff",
        block_background_fill_dark="#ffffff",
        block_border_width="1px",
        block_border_color="#d7e2dd",
        block_border_color_dark="#d7e2dd",
        block_label_background_fill="#edf2f0",
        block_label_background_fill_dark="#edf2f0",
        block_label_text_color="#374a44",
        block_label_text_color_dark="#374a44",
        block_title_text_color="#12201c",
        block_title_text_color_dark="#12201c",
        block_info_text_color="#52645e",
        block_info_text_color_dark="#52645e",
        block_shadow="none",
        block_shadow_dark="none",
        border_color_primary="#d7e2dd",
        border_color_primary_dark="#d7e2dd",
        border_color_accent="#0f6b50",
        border_color_accent_dark="#0f6b50",
        input_background_fill="#ffffff",
        input_background_fill_dark="#ffffff",
        input_background_fill_focus="#ffffff",
        input_background_fill_focus_dark="#ffffff",
        input_border_color="#cbd8d2",
        input_border_color_dark="#cbd8d2",
        input_border_color_focus="#0f6b50",
        input_border_color_focus_dark="#0f6b50",
        input_placeholder_color="#6b7d77",
        input_placeholder_color_dark="#6b7d77",
        button_primary_background_fill="#0f6b50",
        button_primary_background_fill_dark="#0f6b50",
        button_primary_background_fill_hover="#0b533d",
        button_primary_background_fill_hover_dark="#0b533d",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        button_secondary_background_fill="#ffffff",
        button_secondary_background_fill_dark="#ffffff",
        button_secondary_background_fill_hover="#e3f1ec",
        button_secondary_background_fill_hover_dark="#e3f1ec",
        button_secondary_text_color="#12201c",
        button_secondary_text_color_dark="#12201c",
        button_secondary_border_color="#d7e2dd",
        button_secondary_border_color_dark="#d7e2dd",
        slider_color="#0f6b50",
        slider_color_dark="#0f6b50",
        table_even_background_fill="#ffffff",
        table_even_background_fill_dark="#ffffff",
        table_odd_background_fill="#f7f9f8",
        table_odd_background_fill_dark="#f7f9f8",
        table_border_color="#d7e2dd",
        table_border_color_dark="#d7e2dd",
        link_text_color="#0f6b50",
        link_text_color_dark="#0f6b50",
        link_text_color_hover="#0b533d",
        link_text_color_hover_dark="#0b533d",
        code_background_fill="#edf2f0",
        code_background_fill_dark="#edf2f0",
    )
