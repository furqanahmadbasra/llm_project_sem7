"""Lazy-cached model loader and streaming ChatML generator for Qalam-0.5B."""

from __future__ import annotations

import gc
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterator

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from app.config import DEFAULT_SYSTEM_PROMPT, MODEL_REGISTRY
from src.chat_output import ChatEndProcessor


@dataclass
class LoadedBundle:
    repo_id: str
    tokenizer: object
    model: object
    stop_ids: list[int]
    processors: list[object]
    device_label: str


class ModelManager:
    """Keeps up to `max_cached` models in RAM/VRAM with thread-safe lazy loading."""

    def __init__(self, max_cached: int = 2, custom_default_path: str | None = None, raw_endings: bool = False):
        self.max_cached = max(1, max_cached)
        self.custom_default_path = custom_default_path
        self.raw_endings = raw_endings
        self._cache: OrderedDict[str, LoadedBundle] = OrderedDict()
        self._lock = threading.Lock()

    def resolve_repo_id(self, model_label_or_path: str) -> str:
        for spec in MODEL_REGISTRY.values():
            if model_label_or_path in (spec.label, spec.key, spec.repo_id):
                if spec.key == "qalam_sft" and self.custom_default_path:
                    return self.custom_default_path
                return spec.repo_id
        return model_label_or_path

    def get(self, model_label_or_path: str) -> LoadedBundle:
        repo_id = self.resolve_repo_id(model_label_or_path)
        with self._lock:
            if repo_id in self._cache:
                self._cache.move_to_end(repo_id)
                return self._cache[repo_id]

            while len(self._cache) >= self.max_cached:
                _, evicted = self._cache.popitem(last=False)
                del evicted
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            bundle = self._load(repo_id)
            self._cache[repo_id] = bundle
            return bundle

    def _load(self, repo_id: str) -> LoadedBundle:
        has_cuda = torch.cuda.is_available()
        if has_cuda:
            cc_major = torch.cuda.get_device_capability(0)[0]
            dtype = torch.bfloat16 if (cc_major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
            device_label = f"{torch.cuda.get_device_name(0)} ({str(dtype).replace('torch.', '')})"
        else:
            dtype = torch.float32
            device_label = "CPU (float32)"

        tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            dtype=dtype,
            trust_remote_code=False,
        )
        if has_cuda:
            model = model.to("cuda")
        model.eval()

        vocab = tokenizer.get_vocab()
        stop_ids = [vocab[t] for t in ("<|im_end|>", "<|endoftext|>") if t in vocab]
        if not stop_ids and tokenizer.eos_token_id is not None:
            stop_ids = [tokenizer.eos_token_id]

        processors: list[object] = []
        end_id = vocab.get("<|im_end|>")
        start_id = vocab.get("<|im_start|>")
        if not self.raw_endings and end_id is not None and start_id is not None:
            weight = model.get_output_embeddings().weight.detach()
            sim = torch.nn.functional.cosine_similarity(weight[start_id].float(), weight[end_id].float(), dim=0)
            if sim.item() > 0.9999:
                processors.append(ChatEndProcessor(end_id))

        return LoadedBundle(
            repo_id=repo_id,
            tokenizer=tokenizer,
            model=model,
            stop_ids=stop_ids,
            processors=processors,
            device_label=device_label,
        )


def _normalize_history(history: list | None) -> list[dict[str, str]]:
    """Accept both Gradio 5+ message dicts and legacy (user, assistant) tuples."""
    messages: list[dict[str, str]] = []
    for item in history or []:
        if isinstance(item, dict):
            role = item.get("role")
            content = item.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    part.get("text", "") if isinstance(part, dict) else str(part) for part in content
                )
            if role in ("user", "assistant") and str(content).strip():
                messages.append({"role": role, "content": str(content)})
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            u, a = item
            if u:
                messages.append({"role": "user", "content": str(u)})
            if a:
                messages.append({"role": "assistant", "content": str(a)})
    return messages


def stream_reply(
    manager: ModelManager,
    model_choice: str,
    prompt: str,
    history: list | None = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 0.9,
) -> Iterator[tuple[str, str]]:
    """Yield `(partial_text, telemetry_status)` tuples while streaming tokens."""
    clean_prompt = (prompt or "").strip()
    if not clean_prompt:
        yield "", "Enter a message in Urdu or English to generate a reply."
        return

    yield "", f"Loading {model_choice}..."
    bundle = manager.get(model_choice)
    tokenizer = bundle.tokenizer
    model = bundle.model

    messages: list[dict[str, str]] = []
    if (system_prompt or "").strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.extend(_normalize_history(history))
    messages.append({"role": "user", "content": clean_prompt})

    if getattr(tokenizer, "chat_template", None):
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        rendered = f"{system_prompt}\nUser: {clean_prompt}\nAssistant:"

    device = next(model.parameters()).device
    inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    do_sample = float(temperature) > 0.01
    gen_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=int(max_new_tokens),
        do_sample=do_sample,
        eos_token_id=bundle.stop_ids,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        logits_processor=bundle.processors or None,
    )
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)

    error_box: list[Exception] = []

    def _run_generate() -> None:
        try:
            with torch.inference_mode():
                model.generate(**gen_kwargs)
        except Exception as exc:  # pragma: no cover - surfaced to UI
            error_box.append(exc)
            streamer.end()

    t0 = time.perf_counter()
    worker = threading.Thread(target=_run_generate, daemon=True)
    worker.start()

    collected = ""
    chunk_count = 0
    for piece in streamer:
        collected += piece
        chunk_count += 1
        elapsed = max(time.perf_counter() - t0, 1e-3)
        yield collected, f"Generating on {bundle.device_label} ({elapsed:.1f}s)"

    worker.join()
    if error_box:
        raise error_box[0]

    elapsed = max(time.perf_counter() - t0, 1e-3)
    token_count = len(tokenizer.encode(collected, add_special_tokens=False)) if collected else 0
    tps = token_count / elapsed
    mode_txt = f"sampled (T={temperature:.2f})" if do_sample else "greedy"
    status = f"{bundle.repo_id} | {token_count} tokens in {elapsed:.1f}s ({tps:.1f} tok/s) | {mode_txt} | {bundle.device_label}"
    yield collected.strip(), status
