"""Offline Qwen chat rendering shared by training and dataset qualification."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

TEMPLATE_SHA = "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375"
TOKENIZER_SHA = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
RENDER_POLICY = {"template_sha256": TEMPLATE_SHA, "tokenizer_sha256": TOKENIZER_SHA,
                 "enable_thinking": False, "preserve_thinking": False,
                 "labels": "jinja-generation-spans-v1", "add_generation_prompt": False}


@lru_cache(maxsize=1)
def template():
    raw = Path(__file__).with_name("chat_template.jinja").read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEMPLATE_SHA:
        raise ValueError("Qwen chat template digest mismatch")
    return raw.decode("utf-8")


def validate_active_loop_reasoning(messages):
    """Ensure every assistant message after the last non-tool user query carries reasoning_content."""
    last_user_idx = -1
    for idx, msg in enumerate(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                trimmed = content.strip()
                if trimmed.startswith("<tool_response>") and trimmed.endswith("</tool_response>"):
                    continue
            last_user_idx = idx
    missing = []
    for idx, msg in enumerate(messages):
        if isinstance(msg, dict) and msg.get("role") == "assistant" and idx > last_user_idx:
            rc = msg.get("reasoning_content")
            if not isinstance(rc, str) or not rc.strip():
                missing.append(idx)
    if missing:
        raise ValueError(f"Missing active-loop reasoning_content on assistant turns: {missing}")


def render_chat_example_qwen(
    tok,
    messages,
    max_len,
    *,
    tools=None,
    enable_thinking=False,
    preserve_thinking=False,
    require_active_reasoning=False,
):
    from transformers.utils.chat_template_utils import render_jinja_template
    if require_active_reasoning:
        validate_active_loop_reasoning(messages)
    # The template iterates arguments as a mapping. Historical tool calls can
    # carry the same mapping as JSON text. Normalize without changing the row.
    normalized = []
    for msg in messages:
        if msg.get("tool_calls"):
            calls = []
            for call in msg["tool_calls"]:
                fn = dict(call.get("function", call))
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                if not isinstance(args, dict):
                    raise ValueError("tool arguments must encode an object")
                calls.append({**call, "function": {**fn, "arguments": args}})
            msg = {**msg, "tool_calls": calls}
        normalized.append(msg)
    texts, all_spans = render_jinja_template([normalized], tools=tools, chat_template=template(),
        return_assistant_tokens_mask=True, enable_thinking=enable_thinking,
        preserve_thinking=preserve_thinking, add_generation_prompt=False)
    encoding = tok.encode(texts[0], add_special_tokens=False)
    ids = encoding.ids[:max_len]
    spans = iter(all_spans[0])
    span = next(spans, None)
    labels = []
    for token, (start, stop) in zip(ids, encoding.offsets):
        while span and start >= span[1]:
            span = next(spans, None)
        labels.append(token if span and start < stop and stop > span[0] else -100)
    return ids, labels
