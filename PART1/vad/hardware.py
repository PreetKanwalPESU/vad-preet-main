"""Hardware detection + tiered model-loading config so the pipeline picks a LLaVA-Next
loading strategy (full precision / 4-bit / 8-bit / CPU-offloaded) and a YOLO checkpoint
size that actually fit the machine it's running on, instead of unconditionally loading
`llava-v1.6-mistral-7b-hf` in fp16 (~14GB) onto whatever GPU happens to be present.

fp16 LLaVA-Next-Mistral-7B does not fit on a 12GB card (and Colab's free-tier T4 is also
16GB, not much bigger) once YOLO + ResNet-50 + the sentence embedder are also resident --
that mismatch is the source of the OOM this module exists to fix. Everything here is
sized relative to that model's known footprint: ~14GB fp16, ~7GB 8-bit, ~4-5GB 4-bit
(bitsandbytes nf4).

`select_llava_kwargs` returns a dict meant to be splatted directly into
`LlavaNextForConditionalGeneration.from_pretrained(model_id, **kwargs)`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class HardwareInfo:
    has_cuda: bool
    gpu_name: str | None
    vram_gb: float  # free VRAM available right now -- what tier selection uses
    total_vram_gb: float  # nominal card capacity -- for display only
    ram_gb: float


def detect_hardware() -> HardwareInfo:
    has_cuda = torch.cuda.is_available()
    gpu_name = None
    vram_gb = 0.0
    total_vram_gb = 0.0

    if has_cuda:
        gpu_name = torch.cuda.get_device_name(0)
        # Free (not total) memory: this GPU is frequently shared with a co-located
        # Ollama server (see vad/ollama_utils.py -- on the target dev machine,
        # OLLAMA_HOST points at what turns out to be the machine's own LAN IP, so
        # Ollama and this pipeline compete for the same card). Nominal card capacity
        # can badly overstate what's actually available to load a model into right
        # now if Ollama is already holding several GB.
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        vram_gb = free_bytes / (1024 ** 3)
        total_vram_gb = total_bytes / (1024 ** 3)

    try:
        import psutil
        ram_gb = psutil.virtual_memory().total / (1024 ** 3)
    except ImportError:
        # psutil isn't a hard dependency of the rest of the pipeline; fall back to a
        # conservative guess rather than crashing hardware detection over it.
        ram_gb = 8.0

    return HardwareInfo(has_cuda=has_cuda, gpu_name=gpu_name, vram_gb=vram_gb,
                         total_vram_gb=total_vram_gb, ram_gb=ram_gb)


def _fp16_kwargs(common: dict) -> dict:
    return {**common, "device_map": "cuda", "torch_dtype": "auto"}


def _8bit_kwargs(common: dict) -> dict:
    from transformers import BitsAndBytesConfig
    return {
        **common,
        "device_map": "auto",
        "quantization_config": BitsAndBytesConfig(load_in_8bit=True),
    }


def _4bit_kwargs(common: dict, hw: HardwareInfo) -> dict:
    from transformers import BitsAndBytesConfig
    gpu_budget = max(hw.vram_gb - 1.5, 1.0)
    return {
        **common,
        "device_map": "auto",
        "max_memory": {0: f"{gpu_budget:.1f}GiB", "cpu": f"{hw.ram_gb:.1f}GiB"},
        "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=True,
        ),
    }


def _cpu_kwargs(common: dict) -> dict:
    return {**common, "device_map": "cpu", "torch_dtype": torch.float32}


def select_llava_kwargs(hw: HardwareInfo | None = None, quantization: str | None = None) -> dict:
    """Picks a `from_pretrained` kwargs dict for `llava-v1.6-mistral-7b-hf` sized to the
    detected VRAM, reserving ~2GB of headroom for YOLO/ResNet-50/the sentence embedder
    that share the same GPU. Falls back to offloading the overflow onto system RAM
    (which is assumed to be more plentiful than VRAM, per this repo's target hardware --
    a 12GB GPU with 32GB+ RAM) rather than refusing to run.

    `quantization` ("fp16" | "8bit" | "4bit" | "cpu") forces a specific tier instead of
    picking one from detected VRAM -- see configs/profiles.yaml / vad/profiles.py for the
    named profiles that set this. Leave as None (or "auto") for automatic detection.
    """
    hw = hw or detect_hardware()
    common = dict(trust_remote_code=True)

    if quantization and quantization != "auto":
        if quantization == "fp16":
            return _fp16_kwargs(common)
        if quantization == "8bit":
            return _8bit_kwargs(common)
        if quantization == "4bit":
            return _4bit_kwargs(common, hw)
        if quantization == "cpu":
            return _cpu_kwargs(common)
        raise ValueError(f"Unknown quantization override {quantization!r}; expected fp16/8bit/4bit/cpu/auto.")

    if not hw.has_cuda:
        return _cpu_kwargs(common)

    if hw.vram_gb >= 24:
        # Comfortably fits fp16 (~14GB) alongside the other models; no quantization
        # accuracy tradeoff needed.
        return _fp16_kwargs(common)

    if hw.vram_gb >= 16:
        # Fits 8-bit (~7-8GB) with room to spare for YOLO/ResNet/embedder.
        return _8bit_kwargs(common)

    if hw.vram_gb >= 6:
        # The default tier for a 12GB card (this repo's target hardware): 4-bit nf4
        # brings the model down to ~4-5GB, leaving several GB for everything else.
        #
        # device_map="auto" still occasionally strands a module or two on CPU even
        # though the model comfortably fits (accelerate's memory estimation is
        # conservative and its greedy layer-packing can leave an indivisible layer
        # without enough contiguous budget). bitsandbytes refuses that combination
        # unless llm_int8_enable_fp32_cpu_offload=True is set explicitly, raising
        # "Some modules are dispatched on the CPU or the disk" instead of just doing
        # it -- so this is set unconditionally as a safety net, not because CPU
        # offload is expected to actually trigger here. Reserving ~1.5GB of headroom
        # via max_memory (for the CUDA context itself plus YOLO/ResNet/the sentence
        # embedder, which load onto the same GPU right after this) also makes that
        # stranding less likely to happen in the first place.
        return _4bit_kwargs(common, hw)

    # Below ~6GB VRAM, 4-bit alone is still tight once YOLO/ResNet/embedder are loaded.
    # Cap what accelerate is allowed to place on the GPU and let it offload the rest of
    # the model's layers onto system RAM (slower, but avoids an OOM crash).
    from transformers import BitsAndBytesConfig
    gpu_budget = max(hw.vram_gb - 1.5, 1.0)
    cpu_budget = min(hw.ram_gb - 4.0, 24.0)
    return {
        **common,
        "device_map": "auto",
        "max_memory": {0: f"{gpu_budget:.1f}GiB", "cpu": f"{max(cpu_budget, 4.0):.1f}GiB"},
        "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=True,
        ),
    }


def select_yolo_weights(hw: HardwareInfo | None = None, checkpoint: str | None = None) -> str:
    """YOLO11 itself is small relative to LLaVA-Next (nano ~5MB, medium ~40MB of
    weights) so this is more about inference-time VRAM/compute than fitting at all --
    picks the nano checkpoint on constrained hardware to leave more headroom for the
    VLM, medium otherwise (this repo's original default).

    `checkpoint` (e.g. "yolo11n.pt"/"yolo11l.pt"/"yolo11x.pt") forces a specific
    weights file instead of picking one from detected VRAM -- see
    configs/profiles.yaml / vad/profiles.py. Leave as None (or "auto") for automatic
    detection.
    """
    if checkpoint and checkpoint != "auto":
        return checkpoint
    hw = hw or detect_hardware()
    if not hw.has_cuda or hw.vram_gb < 8:
        return "yolo11n.pt"
    return "yolo11m.pt"


def print_hardware_report(hw: HardwareInfo | None = None, quantization: str | None = None,
                           yolo_checkpoint: str | None = None) -> HardwareInfo:
    hw = hw or detect_hardware()
    print("=" * 60)
    print("Hardware detection")
    print("=" * 60)
    if hw.has_cuda:
        print(f"GPU: {hw.gpu_name}  ({hw.vram_gb:.1f} GB free / {hw.total_vram_gb:.1f} GB total VRAM)")
        if hw.total_vram_gb - hw.vram_gb > 1.0:
            print(f"  Note: {hw.total_vram_gb - hw.vram_gb:.1f} GB is already in use by another "
                  f"process (e.g. Ollama) -- call vad.ollama_utils.unload_all() first to reclaim it.")
    else:
        print("GPU: none (CPU only)")
    print(f"RAM: {hw.ram_gb:.1f} GB")

    llava_kwargs = select_llava_kwargs(hw, quantization=quantization)
    quant = llava_kwargs.get("quantization_config")
    if not hw.has_cuda:
        strategy = "CPU, float32"
    elif quant is None:
        strategy = "GPU, fp16/bf16 (no quantization)"
    elif getattr(quant, "load_in_8bit", False):
        strategy = "GPU, 8-bit quantized"
    elif (not quantization or quantization == "auto") and hw.vram_gb < 6:
        strategy = "GPU+CPU offload, 4-bit quantized (VRAM is tight)"
    else:
        strategy = "GPU, 4-bit quantized"
    if quantization and quantization != "auto":
        print(f"LLaVA-Next-7B load strategy: {strategy}  (forced via profile: quantization={quantization})")
    else:
        print(f"LLaVA-Next-7B load strategy: {strategy}")
    yolo_choice = select_yolo_weights(hw, checkpoint=yolo_checkpoint)
    print(f"YOLO checkpoint: {yolo_choice}" + (f"  (forced via profile)" if yolo_checkpoint and yolo_checkpoint != "auto" else ""))
    print("=" * 60)
    return hw
