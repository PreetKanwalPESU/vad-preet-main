"""Multi-VLM caption comparison: BLIP, Ollama-served vision models (recommended), and
raw-transformers Phi-3-Vision/LLaVA-Next (kept for reference, not recommended locally).

The proposal's contribution #2 is "we compare the efficacy of several modern VLMs for
the task of generating descriptive captions for surveillance scenes" (Section 6.4,
Table 3: inference time + BERTScore per VLM) -- the notebook only ever implemented
LLaVA-Next, so this module fills that gap.

**Preferred path: Ollama.** Loading Phi-3-Vision/LLaVA-Next directly via `transformers`
requires ~8-14GB of VRAM (even 4-bit-quantized, it's tight below ~6GB) and, in testing,
Phi-3-Vision's custom `trust_remote_code` modeling code turned out to predate
transformers' current `Cache` API, needing `use_cache=False` to even run correctly --
which made a single caption impractically slow on constrained hardware. Ollama sidesteps
all of this: it serves quantized models efficiently (locally or on a remote host you
already have configured via `OLLAMA_HOST`, same as this pipeline's `llama3:8b` reasoning
engine) without any of the above compatibility issues. `caption_with_ollama()` is the
recommended way to add a second/third VLM to the comparison; `caption_with_phi3_vision`/
`caption_with_llava_next` (raw transformers) are kept below for reference and for users
with a large enough local GPU, with their known compatibility caveats documented inline.

Models are loaded and captioned **one at a time, then fully unloaded** (`del` +
`torch.cuda.empty_cache()`) before the next is loaded when using the transformers path,
since LLaVA-Next-Mistral-7B and Phi-3-Vision don't fit in VRAM simultaneously on modest
GPUs (this was written against a 6GB laptop GPU). `quantize=True` loads them in 4-bit
(bitsandbytes) so they fit at all on constrained hardware.

No ground-truth human captions exist for the UCSD/Avenue benchmark frames used elsewhere
in this repo (unlike the proposal's own datasets), so BERTScore here is computed
**pairwise between models**, as a proxy for caption agreement -- clearly a different
measurement from the proposal's ground-truth-referenced BERTScore, and documented as such
rather than presented as a reproduction of Table 3's exact numbers.
"""

from __future__ import annotations

import gc
import io
import os
import time
from dataclasses import dataclass

import torch
from PIL import Image


@dataclass
class CaptionResult:
    model_name: str
    caption: str
    inference_time_seconds: float


DEFAULT_PROMPT = "Describe the scene in one or two short sentences. Focus on people, vehicles, and activities."


def caption_with_ollama(image: Image.Image, model: str = "llama3.2-vision", prompt: str = DEFAULT_PROMPT, host: str | None = None) -> CaptionResult:
    """Caption via any vision-capable Ollama model (e.g. `llama3.2-vision`, `llava`,
    `bakllava`, or the small `moondream` for local/offline use). Uses whichever
    `OLLAMA_HOST` is already configured (same remote/local server this pipeline's
    `llama3:8b` reasoning engine talks to) unless `host` overrides it -- no local GPU
    or model download required beyond `ollama pull <model>` on that server."""
    import ollama

    if host:
        os.environ["OLLAMA_HOST"] = host

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    image_bytes = buf.getvalue()

    t0 = time.time()
    response = ollama.chat(model=model, messages=[{"role": "user", "content": prompt, "images": [image_bytes]}])
    caption = response["message"]["content"].strip()
    elapsed = time.time() - t0

    return CaptionResult(f"Ollama:{model}", caption, elapsed)


def _free_gpu(*objs):
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def caption_with_blip(image: Image.Image, device: str = "cuda", model_id: str = "Salesforce/blip-image-captioning-large") -> CaptionResult:
    from transformers import BlipForConditionalGeneration, BlipProcessor

    processor = BlipProcessor.from_pretrained(model_id)
    model = BlipForConditionalGeneration.from_pretrained(model_id).to(device)
    model.eval()

    t0 = time.time()
    inputs = processor(image, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=40)
    caption = processor.decode(out[0], skip_special_tokens=True).strip()
    elapsed = time.time() - t0

    _free_gpu(model, processor)
    return CaptionResult("BLIP", caption, elapsed)


def _patch_dynamic_cache_seen_tokens():
    """Phi-3-Vision's custom modeling code (loaded via trust_remote_code) predates
    transformers' Cache API refactor and accesses `past_key_values.seen_tokens`, which
    newer transformers versions removed from `DynamicCache` in favor of
    `get_seq_length()`. Add it back as a thin compatibility property rather than pinning
    an older transformers version (which would risk breaking LLaVA-Next/BLIP elsewhere
    in this module)."""
    from transformers.cache_utils import DynamicCache

    if not hasattr(DynamicCache, "seen_tokens"):
        DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())
    if not hasattr(DynamicCache, "get_max_length"):
        DynamicCache.get_max_length = lambda self: self.get_max_cache_shape()
    if not hasattr(DynamicCache, "get_usable_length"):
        DynamicCache.get_usable_length = lambda self, new_seq_length, layer_idx=0: self.get_seq_length(layer_idx)


def caption_with_phi3_vision(image: Image.Image, device: str = "cuda", prompt: str = DEFAULT_PROMPT, quantize: bool = True) -> CaptionResult:
    from transformers import AutoModelForCausalLM, AutoProcessor

    _patch_dynamic_cache_seen_tokens()

    model_id = "microsoft/Phi-3-vision-128k-instruct"
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

    kwargs = dict(trust_remote_code=True, _attn_implementation="eager")
    if quantize and device == "cuda":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        kwargs["device_map"] = "cuda"
    else:
        kwargs["torch_dtype"] = torch.float16 if device == "cuda" else torch.float32
        kwargs["device_map"] = device
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()

    messages = [{"role": "user", "content": f"<|image_1|>\n{prompt}"}]
    chat_prompt = processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    t0 = time.time()
    inputs = processor(chat_prompt, [image], return_tensors="pt").to(device)
    with torch.no_grad():
        # use_cache=False: Phi-3-Vision's custom (trust_remote_code) modeling code predates
        # transformers' Cache API refactor and its KV-cache tensor-shape assumptions no
        # longer hold against the current DynamicCache implementation (beyond what the
        # seen_tokens/get_max_length/get_usable_length shims above can paper over).
        # Disabling the cache re-runs the full forward pass each step -- slower, but
        # correct, and fine for a single ~60-token caption.
        generated_ids = model.generate(**inputs, max_new_tokens=60, use_cache=False, eos_token_id=processor.tokenizer.eos_token_id)
    generated_ids = generated_ids[:, inputs["input_ids"].shape[1]:]
    caption = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    elapsed = time.time() - t0

    _free_gpu(model, processor)
    return CaptionResult("Phi-3-Vision", caption, elapsed)


def caption_with_llava_next(image: Image.Image, device: str = "cuda", prompt: str = DEFAULT_PROMPT, quantize: bool = True) -> CaptionResult:
    from transformers import LlavaNextForConditionalGeneration, LlavaNextProcessor

    model_id = "llava-hf/llava-v1.6-mistral-7b-hf"
    processor = LlavaNextProcessor.from_pretrained(model_id, trust_remote_code=True)

    kwargs = dict(trust_remote_code=True)
    if quantize and device == "cuda":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        kwargs["device_map"] = "cuda"
    else:
        kwargs["torch_dtype"] = torch.float16 if device == "cuda" else torch.float32
        kwargs["device_map"] = device
    model = LlavaNextForConditionalGeneration.from_pretrained(model_id, **kwargs)
    model.eval()

    full_prompt = f"[INST] <image>\n{prompt} [/INST]"

    t0 = time.time()
    # Keyword args: LlavaNextProcessor.__call__ is (images, text, ...) on the installed
    # transformers version -- see the matching fix/comment in vad/analyzer.py.
    inputs = processor(images=image, text=full_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=60, do_sample=False, temperature=0.0,
                                        pad_token_id=processor.tokenizer.eos_token_id)
    output_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    if "[/INST]" in output_text:
        output_text = output_text.split("[/INST]")[-1].strip()
    elapsed = time.time() - t0

    _free_gpu(model, processor)
    return CaptionResult("LLaVA-Next", output_text.strip(), elapsed)


CAPTIONERS = {
    "BLIP": caption_with_blip,
    "Phi-3-Vision": caption_with_phi3_vision,
    "LLaVA-Next": caption_with_llava_next,
}


def compare_vlms_on_frame(image: Image.Image, prompt: str = DEFAULT_PROMPT, device: str | None = None,
                           models: tuple[str, ...] = ("BLIP", "ollama:llama3.2-vision"), quantize: bool = True,
                           ollama_host: str | None = None) -> list[CaptionResult]:
    """Caption one frame with each requested VLM, sequentially (load -> caption -> unload
    for the transformers path, so peak VRAM is bounded by the single largest model).

    `models` entries prefixed `ollama:` (e.g. `"ollama:llama3.2-vision"`, `"ollama:llava"`,
    `"ollama:moondream"` for a small local model) are captioned via `caption_with_ollama` --
    the recommended path (see module docstring). Bare `"BLIP"`/`"Phi-3-Vision"`/`"LLaVA-Next"`
    use the raw-transformers path in `CAPTIONERS` (kept for reference/large-GPU use)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for name in models:
        print(f"  Loading {name}...")
        try:
            if name.startswith("ollama:"):
                result = caption_with_ollama(image, model=name.split(":", 1)[1], prompt=prompt, host=ollama_host)
            elif name == "BLIP":
                result = caption_with_blip(image, device=device)
            else:
                result = CAPTIONERS[name](image, device=device, prompt=prompt, quantize=quantize)
            print(f"    {name}: {result.inference_time_seconds:.2f}s -> {result.caption!r}")
            results.append(result)
        except Exception as e:
            print(f"    {name} failed: {e}")
            results.append(CaptionResult(name, f"[ERROR: {e}]", float("nan")))
    return results


def pairwise_bertscore(results: list[CaptionResult]) -> dict[str, float]:
    """Inter-model caption agreement via BERTScore F1, averaged over all pairs involving
    each model. This is a proxy for the proposal's ground-truth-referenced BERTScore
    (Table 3) -- there's no human-annotated caption ground truth for the UCSD/Avenue
    frames used elsewhere in this repo, so agreement-with-other-models is the closest
    available substitute, not a reproduction of the original metric."""
    from bert_score import score as bert_score_fn

    valid = [r for r in results if not r.caption.startswith("[ERROR")]
    if len(valid) < 2:
        return {}

    pair_scores: dict[str, list[float]] = {r.model_name: [] for r in valid}
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            a, b = valid[i], valid[j]
            _, _, f1 = bert_score_fn([a.caption], [b.caption], lang="en", verbose=False)
            pair_scores[a.model_name].append(float(f1[0]))
            pair_scores[b.model_name].append(float(f1[0]))

    return {name: float(sum(vals) / len(vals)) for name, vals in pair_scores.items() if vals}
