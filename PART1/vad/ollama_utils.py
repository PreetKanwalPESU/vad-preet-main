"""Coordinates GPU memory between Ollama and this pipeline's own torch/transformers
models when both share the same GPU.

`OLLAMA_HOST` in this repo's notebooks defaults to a "remote" address that, on the
target dev machine, is actually that machine's own LAN IP -- so Ollama and
LLaVA-Next/YOLO/ResNet-50 are competing for the same 12GB card, not two separate GPUs.
Ollama keeps a model resident in VRAM for `keep_alive` (default 5 minutes) after its
last use, so testing the connection (which runs a real chat/generate call) leaves that
model's weights occupying several GB right up until local models try to load -- this
module unloads it explicitly instead of waiting that out.

Unloading is asynchronous server-side (confirmed by polling `ollama ps` against a live
server: the model was still listed immediately after the unload request and gone ~3
seconds later), so `unload_model`/`unload_all` poll until the model is actually gone
rather than firing the request and assuming the VRAM is free.
"""

from __future__ import annotations

import os
import time

import ollama


def _client(host: str | None = None):
    host = host or os.environ.get("OLLAMA_HOST")
    return ollama.Client(host=host) if host else ollama


def list_loaded_models(host: str | None = None) -> list[str]:
    """Names of models Ollama currently has resident in memory (`ollama ps`)."""
    try:
        response = _client(host).ps()
    except Exception as e:
        print(f"Could not query loaded Ollama models: {e}")
        return []
    return [m.model for m in response.models if m.model]


def unload_model(model: str, host: str | None = None, timeout: float = 20.0) -> bool:
    """Requests Ollama unload `model` (keep_alive=0) and blocks until it no longer
    appears in `ollama ps`, or `timeout` seconds elapse. Returns whether it was
    confirmed unloaded."""
    client = _client(host)
    try:
        # An empty prompt with keep_alive=0 unloads without running real inference.
        client.generate(model=model, prompt="", keep_alive=0)
    except Exception as e:
        print(f"Could not request unload for Ollama model {model}: {e}")
        return False

    deadline = time.time() + timeout
    while time.time() < deadline:
        if model not in list_loaded_models(host=host):
            print(f"Unloaded Ollama model: {model}")
            return True
        time.sleep(0.5)

    print(f"Timed out waiting for Ollama to unload {model} (still resident after {timeout}s)")
    return False


def unload_all(host: str | None = None, timeout: float = 20.0) -> None:
    """Unloads every model Ollama currently has resident -- call before loading
    LLaVA-Next/YOLO/ResNet-50 onto a GPU that Ollama might also be using, so their
    VRAM budget reflects reality instead of whatever Ollama left loaded from a
    previous chat/generate call."""
    loaded = list_loaded_models(host=host)
    if not loaded:
        return
    print(f"Unloading Ollama model(s) to free GPU memory before loading local models: {', '.join(loaded)}")
    for name in loaded:
        unload_model(name, host=host, timeout=timeout)
