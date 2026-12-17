"""Thin client for local Ollama models through its OpenAI-compatible endpoint."""

import os

from openai import BadRequestError, OpenAI

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/v1")
client = OpenAI(base_url=OLLAMA_URL, api_key="ollama", timeout=900)

_no_tool_models: set[str] = set()


def supports_tools(model: str) -> bool:
    return model not in _no_tool_models


def chat(model: str, messages: list[dict], tools: list[dict] | None = None,
         temperature: float = 0.0, max_tokens: int = 512, num_ctx: int = 8192):
    """One chat completion. Returns the OpenAI message object.

    Models that Ollama reports as not supporting tools are remembered and retried without them;
    callers check `supports_tools()` to switch to the text tool protocol.
    """
    kwargs = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens,
                  extra_body={"options": {"num_ctx": num_ctx}})
    if tools and supports_tools(model):
        try:
            return client.chat.completions.create(tools=tools, **kwargs).choices[0].message
        except BadRequestError as e:
            if "does not support tools" not in str(e):
                raise
            _no_tool_models.add(model)
    return client.chat.completions.create(**kwargs).choices[0].message


def complete(model: str, prompt: str, system: str = "", temperature: float = 0.8, max_tokens: int = 1200) -> str:
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    return chat(model, messages, temperature=temperature, max_tokens=max_tokens).content or ""
