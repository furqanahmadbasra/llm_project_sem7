"""Dark Gradio theme using the supplied design tokens."""

from pathlib import Path

import gradio as gr


def load_css() -> str:
    return Path(__file__).with_name("styles.css").read_text(encoding="utf-8")


def build_theme() -> gr.Theme:
    theme = gr.themes.Base(
        neutral_hue=gr.themes.colors.gray,
        radius_size=gr.themes.sizes.radius_md,
        font=["Inter", "SF Pro Text", "Segoe UI", "Noto Naskh Arabic", "sans-serif"],
        font_mono=["JetBrains Mono", "SF Mono", "Consolas", "monospace"],
    )
    tokens = {
        "body_background_fill": "var(--q-canvas)",
        "body_text_color": "var(--q-ink)",
        "body_text_color_subdued": "var(--q-muted)",
        "background_fill_primary": "var(--q-surface-1)",
        "background_fill_secondary": "var(--q-surface-2)",
        "panel_background_fill": "var(--q-surface-1)",
        "panel_border_color": "var(--q-border)",
        "block_background_fill": "var(--q-surface-1)",
        "block_border_color": "var(--q-border)",
        "block_label_background_fill": "var(--q-surface-1)",
        "block_label_text_color": "var(--q-muted)",
        "block_title_text_color": "var(--q-ink)",
        "block_info_text_color": "var(--q-subtle)",
        "border_color_primary": "var(--q-border)",
        "border_color_accent": "var(--q-focus)",
        "input_background_fill": "var(--q-surface-1)",
        "input_background_fill_focus": "var(--q-surface-1)",
        "input_border_color": "var(--q-border-strong)",
        "input_border_color_focus": "var(--q-focus)",
        "input_placeholder_color": "var(--q-subtle)",
        "button_primary_background_fill": "var(--q-primary)",
        "button_primary_background_fill_hover": "var(--q-hover)",
        "button_primary_text_color": "var(--q-on-primary)",
        "button_secondary_background_fill": "var(--q-surface-1)",
        "button_secondary_background_fill_hover": "var(--q-surface-2)",
        "button_secondary_text_color": "var(--q-ink)",
        "button_secondary_border_color": "var(--q-border)",
        "slider_color": "var(--q-primary)",
        "code_background_fill": "var(--q-surface-3)",
        "link_text_color": "var(--q-hover)",
        "link_text_color_hover": "var(--q-ink)",
    }
    return theme.set(
        **tokens,
        **{f"{name}_dark": value for name, value in tokens.items()},
        block_shadow="none",
        block_shadow_dark="none",
        block_border_width="1px",
    )
