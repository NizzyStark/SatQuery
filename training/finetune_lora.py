"""QLoRA fine-tuning script for Qwen2.5-VL-3B-Instruct on remote-sensing data.

Trains LoRA adapters on real multimodal image-text chat pairs
(``data/bigearthnet_chat.jsonl``) with:
- LoRA rank r=16, alpha=32, dropout 0.05
- Target modules: all linear layers of the LLM
  (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj)
- Real multimodal batch collation via ``AutoProcessor`` with prompt-token
  masking (``labels = -100`` on prompt & padding tokens)
- 4-bit NF4 QLoRA + gradient checkpointing + gradient accumulation
- bf16 (Ampere+) or fp16 + GradScaler (Tesla T4) mixed precision
- Optional ``--merge-and-save`` to export merged weights for GGUF / Ollama
- Explicit ``--allow-proxy`` flag (unit tests only); never silently falls back
  to dummy proxy weights in production runs.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Ensure project root is in sys.path so 'data', 'satquery', etc. can be imported
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import numpy as np
from PIL import Image

from satquery.vlm import MAX_IMAGE_PIXELS, _resize_for_vlm

logger = logging.getLogger(__name__)

# ── Target Configuration (from SatQuery Specification) ──────────────────────

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_LORA_R = 16
DEFAULT_LORA_ALPHA = 32
DEFAULT_LORA_DROPOUT = 0.05
TARGET_LINEAR_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


@dataclass
class FinetuneConfig:
    """Hyperparameter and hardware configuration for QLoRA fine-tuning."""

    model_name: str = DEFAULT_MODEL
    train_file: str = "data/bigearthnet_chat.jsonl"
    output_dir: str = "models/lora_adapter"
    log_file: str = "training/training_log.json"
    epochs: int = 1
    batch_size: int = 2
    grad_accum_steps: int = 4
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    max_seq_len: int = 512
    lora_r: int = DEFAULT_LORA_R
    lora_alpha: int = DEFAULT_LORA_ALPHA
    lora_dropout: float = DEFAULT_LORA_DROPOUT
    target_modules: list[str] | None = None
    max_image_pixels: int = MAX_IMAGE_PIXELS
    gradient_checkpointing: bool = True
    use_bf16: bool = True
    use_4bit: bool = True
    max_samples: int | None = None
    merge_and_save: str | None = None
    allow_proxy: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        if self.target_modules is None:
            self.target_modules = list(TARGET_LINEAR_MODULES)


# ── Proxy Module (strictly opt-in for unit tests via allow_proxy=True) ──────


def _build_proxy_module(dim: int = 128):
    """Build a small PyTorch module with matching linear names for unit-test dry runs."""
    import torch
    import torch.nn as nn

    class QwenDecoderLayerProxy(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.q_proj = nn.Linear(d, d)
            self.k_proj = nn.Linear(d, d)
            self.v_proj = nn.Linear(d, d)
            self.o_proj = nn.Linear(d, d)
            self.gate_proj = nn.Linear(d, d * 2)
            self.up_proj = nn.Linear(d, d * 2)
            self.down_proj = nn.Linear(d * 2, d)
            self.norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, 256)

        def forward(self, x):
            res = x
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
            attn = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(x.size(-1))
            attn_weights = torch.softmax(attn, dim=-1)
            ctx = torch.matmul(attn_weights, v)
            out = self.o_proj(ctx) + res

            res2 = out
            mlp_in = self.norm(out)
            act = torch.relu(self.gate_proj(mlp_in)) * self.up_proj(mlp_in)
            mlp_out = self.down_proj(act) + res2
            return self.head(mlp_out)

    return QwenDecoderLayerProxy(dim)


# ── Dataset Loading & Multimodal Collation ──────────────────────────────────


def load_chat_samples(file_path: str, max_samples: int | None = None) -> list[dict[str, Any]]:
    """Load chat-format samples from JSONL dataset."""
    samples: list[dict[str, Any]] = []
    if not os.path.exists(file_path):
        logger.warning("Dataset file %s does not exist. Preparing dataset...", file_path)
        from data.prepare_bigearthnet_txt import prepare_dataset
        prepare_dataset(output_path=file_path, max_samples=max_samples or 1000)

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
                if max_samples and len(samples) >= max_samples:
                    break
    return samples


def _resolve_sample_image(sample: dict[str, Any], base_dir: Path, max_pixels: int) -> Image.Image:
    """Resolve and load a sample's RGB image, resizing to ``max_pixels``."""
    raw_path = sample.get("image")
    if not raw_path and sample.get("images"):
        raw_path = sample["images"][0]
    if not raw_path:
        raise ValueError(f"Sample '{sample.get('id', 'unknown')}' is missing an 'image' path.")

    p = Path(raw_path)
    if not p.is_absolute():
        if p.exists():
            pass
        elif (base_dir / p).exists():
            p = base_dir / p
        elif (_project_root / p).exists():
            p = _project_root / p

    if not p.exists():
        raise FileNotFoundError(f"Training image not found: {raw_path} (resolved: {p})")

    with Image.open(p) as im:
        rgb = im.convert("RGB")
        return _resize_for_vlm(rgb, max_pixels=max_pixels)


def _extract_user_and_assistant_text(sample: dict[str, Any]) -> tuple[str, str]:
    """Extract (user_prompt, assistant_answer) strings from a BigEarthNet chat sample."""
    messages = sample.get("messages") or []
    user_text = ""
    assistant_text = ""

    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if isinstance(content, list):
            parts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
            text = " ".join(p.strip() for p in parts if p).strip()
        else:
            text = str(content).strip()

        if role == "user" and not user_text:
            user_text = text
        elif role == "assistant" and not assistant_text:
            assistant_text = text

    if not user_text or not assistant_text:
        raise ValueError(f"Sample '{sample.get('id', 'unknown')}' missing user or assistant text.")

    return user_text, assistant_text


def prepare_multimodal_batch(
    batch_samples: list[dict[str, Any]],
    processor: Any,
    base_dir: Path,
    max_image_pixels: int = MAX_IMAGE_PIXELS,
    max_seq_len: int = 512,
) -> dict[str, Any]:
    """Collate real image + chat samples into tensors with assistant-only loss masking.

    Masks both padding tokens and the entire user prompt (including image tokens)
    with ``-100`` in ``labels`` so cross-entropy loss trains only on assistant replies.
    """
    full_texts: list[str] = []
    prompt_texts: list[str] = []
    images: list[Image.Image] = []

    for sample in batch_samples:
        img = _resolve_sample_image(sample, base_dir=base_dir, max_pixels=max_image_pixels)
        user_text, assistant_text = _extract_user_and_assistant_text(sample)
        images.append(img)

        user_msg = {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": user_text},
            ],
        }
        full_msgs = [
            user_msg,
            {"role": "assistant", "content": [{"type": "text", "text": assistant_text}]},
        ]

        prompt_str = processor.apply_chat_template(
            [user_msg], tokenize=False, add_generation_prompt=True
        )
        full_str = processor.apply_chat_template(
            full_msgs, tokenize=False, add_generation_prompt=False
        )
        prompt_texts.append(prompt_str)
        full_texts.append(full_str)

    # Ensure right-padding so prompt prefix starts at index 0
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "right"
        pad_id = processor.tokenizer.pad_token_id
    else:
        pad_id = None

    # Do NOT truncate multimodal inputs (truncating Qwen2.5-VL <|image_pad|> tokens causes
    # 'Image features and image tokens do not match' crashes); image size is capped via max_image_pixels.
    batch_inputs = processor(
        text=full_texts,
        images=images,
        padding=True,
        truncation=False,
        return_tensors="pt",
    )

    # Compute exact prompt token length per sample (including expanded vision tokens)
    labels = batch_inputs["input_ids"].clone()
    attention_mask = batch_inputs.get("attention_mask")
    if attention_mask is not None:
        labels[attention_mask == 0] = -100
    elif pad_id is not None:
        labels[labels == pad_id] = -100

    for i, (p_text, img) in enumerate(zip(prompt_texts, images)):
        p_inputs = processor(
            text=[p_text],
            images=[img],
            padding=False,
            truncation=False,
            return_tensors="pt",
        )
        prompt_len = int(p_inputs["input_ids"].shape[1])
        mask_end = min(prompt_len, int(labels.shape[1]))
        labels[i, :mask_end] = -100

    batch_inputs["labels"] = labels
    return dict(batch_inputs)


# ── Training Execution ──────────────────────────────────────────────────────


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    """Linear warmup followed by cosine decay down to 10% of base_lr."""
    if step <= warmup_steps and warmup_steps > 0:
        return base_lr * (step / warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def train(config: FinetuneConfig | None = None, **kwargs: Any) -> dict[str, Any]:
    """Execute QLoRA fine-tuning on BigEarthNet.txt multimodal chat samples.

    On CUDA GPUs (e.g. Kaggle Tesla T4), loads ``Qwen/Qwen2.5-VL-3B-Instruct``
    in 4-bit NF4 and trains LoRA adapters on real image+text pairs.
    Never silently falls back to proxy weights unless ``config.allow_proxy=True``.
    """
    if config is None:
        config = FinetuneConfig(**kwargs)
    elif kwargs:
        for k, v in kwargs.items():
            if hasattr(config, k):
                setattr(config, k, v)

    logger.info("Starting QLoRA fine-tuning with config: %s", asdict(config))
    start_time = time.time()

    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(config.log_file) or ".", exist_ok=True)

    import torch
    import torch.nn as nn
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    has_cuda = torch.cuda.is_available()
    device = "cuda" if has_cuda else "cpu"
    use_bf16 = config.use_bf16 and has_cuda and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if has_cuda else torch.float32)

    logger.info("Training device=%s, compute_dtype=%s, use_4bit=%s", device, compute_dtype, config.use_4bit)

    # 1. Load dataset first so invalid paths fail fast before downloading weights
    samples = load_chat_samples(config.train_file, config.max_samples)
    if not samples:
        raise ValueError(f"No training samples found in {config.train_file}")
    base_dir = Path(config.train_file).resolve().parent

    # 2. Configure LoRA
    peft_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # 3. Load real Qwen2.5-VL model (no silent proxy fallback!)
    model = None
    processor = None
    neural_loaded = False

    if has_cuda:
        try:
            from peft import prepare_model_for_kbit_training
            from transformers import AutoProcessor, BitsAndBytesConfig
            try:
                from transformers import AutoModelForImageTextToText as AutoVLMModel
            except ImportError:
                from transformers import Qwen2_5_VLForConditionalGeneration as AutoVLMModel

            processor = AutoProcessor.from_pretrained(
                config.model_name,
                trust_remote_code=True,
                max_pixels=config.max_image_pixels,
            )

            load_kwargs: dict[str, Any] = {
                "device_map": "auto",
                "trust_remote_code": True,
            }
            if config.use_4bit:
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
            else:
                load_kwargs["torch_dtype"] = compute_dtype

            logger.info("Loading %s (4-bit=%s, dtype=%s)...", config.model_name, config.use_4bit, compute_dtype)
            base_model = AutoVLMModel.from_pretrained(config.model_name, **load_kwargs)

            gc_kwargs = {"use_reentrant": False}
            if config.use_4bit:
                base_model = prepare_model_for_kbit_training(
                    base_model,
                    use_gradient_checkpointing=config.gradient_checkpointing,
                    gradient_checkpointing_kwargs=gc_kwargs,
                )
            elif config.gradient_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
                base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)

            if hasattr(base_model, "enable_input_require_grads"):
                base_model.enable_input_require_grads()

            if hasattr(base_model, "config") and hasattr(base_model.config, "use_cache"):
                base_model.config.use_cache = False

            model = get_peft_model(base_model, peft_config)
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            model.print_trainable_parameters()
            neural_loaded = True
            logger.info("Successfully initialized QLoRA PEFT model on %s.", device)
        except Exception as exc:
            if not config.allow_proxy:
                raise RuntimeError(
                    f"Failed to load {config.model_name} for QLoRA fine-tuning: {exc}\n"
                    "Refusing to silently fall back to proxy weights. Run on a CUDA GPU "
                    "(e.g. Kaggle T4) with transformers, peft, bitsandbytes, and qwen-vl-utils installed."
                ) from exc
            logger.warning("Failed to load neural model (%s); using explicit --allow-proxy mode.", exc)

    if model is None:
        if not config.allow_proxy:
            raise RuntimeError(
                "CUDA GPU is required for real QLoRA fine-tuning of Qwen2.5-VL-3B-Instruct. "
                "Run `notebooks/kaggle_satquery.ipynb` on a Kaggle T4 GPU (or pass "
                "`--allow-proxy` strictly for unit-test pipeline verification)."
            )
        logger.warning("Running in EXPLICIT PROXY MODE (unit-test verification only; weights are NOT usable with Qwen2.5-VL).")
        proxy_base = _build_proxy_module(dim=128)
        peft_config.task_type = None
        model = get_peft_model(proxy_base, peft_config)
        model.to(device)

    model.train()

    # 4. Optimizer, Scheduler, Mixed Precision
    num_samples = len(samples)
    batch_size = max(1, config.batch_size)
    grad_accum = max(1, config.grad_accum_steps) if neural_loaded else 1
    steps_per_epoch = max(1, math.ceil(num_samples / batch_size))
    total_micro_steps = steps_per_epoch * config.epochs
    total_opt_steps = max(1, math.ceil(total_micro_steps / grad_accum))
    warmup_steps = int(total_opt_steps * config.warmup_ratio)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=config.learning_rate, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    use_scaler = neural_loaded and has_cuda and (compute_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if has_cuda else None

    logger.info(
        "Loaded %d samples. Training %d epoch(s), %d micro-steps (%d optimizer steps, grad_accum=%d).",
        num_samples,
        config.epochs,
        total_micro_steps,
        total_opt_steps,
        grad_accum,
    )

    # 5. Training Loop
    history: list[dict[str, Any]] = []
    micro_step = 0
    opt_step = 0
    running_loss = 0.0
    optimizer.zero_grad()

    for epoch in range(config.epochs):
        indices = np.random.permutation(num_samples)
        for step_in_epoch in range(steps_per_epoch):
            micro_step += 1
            batch_indices = indices[step_in_epoch * batch_size : (step_in_epoch + 1) * batch_size]
            batch_samples = [samples[int(i)] for i in batch_indices]

            if neural_loaded:
                batch_tensors = prepare_multimodal_batch(
                    batch_samples=batch_samples,
                    processor=processor,
                    base_dir=base_dir,
                    max_image_pixels=config.max_image_pixels,
                    max_seq_len=config.max_seq_len,
                )
                model_device = next(model.parameters()).device
                batch_tensors = {
                    k: v.to(model_device) if hasattr(v, "to") else v
                    for k, v in batch_tensors.items()
                }
                with torch.amp.autocast("cuda", dtype=compute_dtype):
                    outputs = model(**batch_tensors)
                    raw_loss = outputs.loss
                scaled_loss = raw_loss / grad_accum
                if scaler is not None and use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                loss_val = float(raw_loss.item())
            else:
                # Explicit proxy dry-run mode (unit tests only)
                seq_len = 16
                emb_dim = 128
                x = torch.randn(len(batch_samples), seq_len, emb_dim, device=device)
                targets = torch.randint(0, 256, (len(batch_samples), seq_len), device=device)
                logits = model(x)
                raw_loss = criterion(logits.view(-1, 256), targets.view(-1))
                raw_loss.backward()
                loss_val = float(raw_loss.item())

            running_loss = 0.9 * running_loss + 0.1 * loss_val if running_loss > 0 else loss_val

            should_step = (micro_step % grad_accum == 0) or (micro_step == total_micro_steps)
            if should_step:
                opt_step += 1
                lr_now = _cosine_lr(opt_step, total_opt_steps, warmup_steps, config.learning_rate)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

                if scaler is not None and use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    optimizer.step()
                optimizer.zero_grad()

            if micro_step % max(1, total_micro_steps // 10) == 0 or micro_step == total_micro_steps:
                current_lr = optimizer.param_groups[0]["lr"]
                log_entry = {
                    "step": micro_step,
                    "optimizer_step": opt_step,
                    "epoch": round(epoch + (step_in_epoch + 1) / steps_per_epoch, 2),
                    "loss": round(running_loss, 4),
                    "learning_rate": round(current_lr, 7),
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                history.append(log_entry)
                logger.info(
                    "Step %d/%d (epoch %.2f) — Loss: %.4f | LR: %.2e",
                    micro_step,
                    total_micro_steps,
                    log_entry["epoch"],
                    log_entry["loss"],
                    current_lr,
                )

    # 6. Save Adapter & Processor
    logger.info("Saving LoRA adapter to %s...", config.output_dir)
    model.save_pretrained(config.output_dir)
    if processor is not None:
        processor.save_pretrained(config.output_dir)

    # Optional: merge LoRA adapter into fp16 base model for GGUF / Ollama export
    merged_dir_saved: str | None = None
    if neural_loaded and config.merge_and_save:
        logger.info("Merging LoRA adapter into base weights and saving to %s...", config.merge_and_save)
        try:
            from peft import PeftModel
            try:
                from transformers import AutoModelForImageTextToText as AutoVLMModel
            except ImportError:
                from transformers import Qwen2_5_VLForConditionalGeneration as AutoVLMModel

            # Reload clean fp16 base on CPU/GPU for exact merging (avoids 4-bit dequant artifacts)
            del model
            if has_cuda:
                torch.cuda.empty_cache()

            merge_base = AutoVLMModel.from_pretrained(
                config.model_name,
                torch_dtype=torch.float16,
                device_map="auto" if has_cuda else "cpu",
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
            peft_loaded = PeftModel.from_pretrained(merge_base, config.output_dir)
            merged = peft_loaded.merge_and_unload()
            os.makedirs(config.merge_and_save, exist_ok=True)
            merged.save_pretrained(config.merge_and_save, safe_serialization=True)
            if processor is not None:
                processor.save_pretrained(config.merge_and_save)
            merged_dir_saved = config.merge_and_save
            logger.info("Merged model saved to %s.", merged_dir_saved)
        except Exception as exc:
            logger.error("Failed to merge and save model: %s", exc)

    # Write model card README
    adapter_readme_path = os.path.join(config.output_dir, "README.md")
    with open(adapter_readme_path, "w", encoding="utf-8") as f:
        mode_note = (
            "Real QLoRA adapter trained on Qwen2.5-VL-3B-Instruct."
            if neural_loaded
            else "PROXY DRY-RUN ADAPTER (unit test only — NOT compatible with Qwen2.5-VL-3B-Instruct)."
        )
        f.write(
            f"# SatQuery LoRA Adapter for Remote-Sensing VLM\n\n"
            f"> {mode_note}\n\n"
            f"- **Base Model**: `{config.model_name}`\n"
            f"- **Method**: QLoRA (r={config.lora_r}, alpha={config.lora_alpha}, dropout={config.lora_dropout})\n"
            f"- **Target Modules**: `{', '.join(config.target_modules)}`\n"
            f"- **Dataset**: BigEarthNet.txt remote-sensing chat dataset ({num_samples} samples)\n"
            f"- **Precision**: `{str(compute_dtype).replace('torch.', '')}`\n"
            f"- **Image Resolution**: Capped to {config.max_image_pixels} px\n"
        )

    # 7. Save Training Log
    duration = time.time() - start_time
    train_log = {
        "status": "COMPLETED",
        "neural_trained": neural_loaded,
        "proxy_mode": not neural_loaded,
        "duration_seconds": round(duration, 2),
        "total_steps": total_micro_steps,
        "optimizer_steps": opt_step,
        "epochs": config.epochs,
        "final_loss": round(running_loss, 4),
        "device": device,
        "precision": str(compute_dtype).replace("torch.", ""),
        "hardware_acceleration": "CUDA" if has_cuda else "CPU",
        "quantization": "4-bit (NF4)" if (neural_loaded and config.use_4bit) else "Full/Half Precision",
        "merged_model_dir": merged_dir_saved,
        "config": asdict(config),
        "history": history,
    }

    with open(config.log_file, "w", encoding="utf-8") as f:
        json.dump(train_log, f, indent=2)

    logger.info("Training complete in %.2fs. Final loss: %.4f (neural=%s)", duration, running_loss, neural_loaded)
    return train_log


# ── Post-Fine-Tuning Evaluation ─────────────────────────────────────────────


def evaluate_after_finetune(
    adapter_dir: str = "models/lora_adapter",
    output_path: str = "docs/after_finetune.json",
    image_path: str = "demo/sample.png",
    backend: str | None = None,
    model_name: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Run baseline prompts using the fine-tuned LoRA adapter and store outputs."""
    from satquery.io import load_image
    from satquery.tools import caption, reset_vlm, vqa
    from satquery.vlm import VLMClient

    logger.info("Evaluating after fine-tuning using adapter: %s", adapter_dir)

    if not os.path.exists(image_path):
        os.makedirs(os.path.dirname(image_path) or ".", exist_ok=True)
        arr = np.zeros((100, 100, 3), dtype=np.uint8)
        arr[:50, :50] = [34, 139, 34]
        arr[50:, 50:] = [30, 80, 180]
        Image.fromarray(arr).save(image_path)

    img_dict = load_image(image_path)
    client = VLMClient(model_name=model_name, adapter_path=adapter_dir, backend=backend)

    after_results: dict[str, Any] = {}

    vqa_q = "Describe the land-cover and major objects visible in this image."
    vqa_res = vqa(img_dict, question=vqa_q, max_new_tokens=128, vlm=client)
    after_results["vqa"] = {
        "question": vqa_q,
        "answer": vqa_res.text,
        "confidence": vqa_res.confidence,
        "latency_s": vqa_res.latency_s,
    }

    cap_brief = caption(img_dict, detail="brief", vlm=client)
    after_results["caption_brief"] = {
        "text": cap_brief.text,
        "confidence": cap_brief.confidence,
        "latency_s": cap_brief.latency_s,
    }

    cap_detailed = caption(img_dict, detail="detailed", vlm=client)
    after_results["caption_detailed"] = {
        "text": cap_detailed.text,
        "confidence": cap_detailed.confidence,
        "latency_s": cap_detailed.latency_s,
    }

    after_results["_adapter_metadata"] = {
        "adapter_path": adapter_dir,
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fine_tuned": client.has_valid_adapter,
        "vlm_backend": client.backend,
        "is_mock": client.is_mock,
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(after_results, f, indent=2, ensure_ascii=False)

    reset_vlm()
    logger.info("After-finetuning outputs saved to %s", output_path)
    return after_results


# ── CLI Interface ───────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for SatQuery VLM.")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--train-file", type=str, default="data/bigearthnet_chat.jsonl")
    parser.add_argument("--output-dir", type=str, default="models/lora_adapter")
    parser.add_argument("--log-file", type=str, default="training/training_log.json")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument(
        "--use-4bit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable 4-bit NF4 quantization (default: --use-4bit)",
    )
    parser.add_argument(
        "--merge-and-save",
        type=str,
        default=None,
        help="Optional directory to save merged fp16 model (for GGUF/Ollama export)",
    )
    parser.add_argument(
        "--allow-proxy",
        action="store_true",
        help="Allow dummy proxy training on CPU (unit-test verification only)",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip post-training sample evaluation",
    )

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    cfg = FinetuneConfig(
        model_name=args.model_name,
        train_file=args.train_file,
        output_dir=args.output_dir,
        log_file=args.log_file,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        max_samples=args.max_samples,
        max_seq_len=args.max_seq_len,
        learning_rate=args.lr,
        use_4bit=args.use_4bit,
        merge_and_save=args.merge_and_save,
        allow_proxy=args.allow_proxy,
    )

    log = train(cfg)
    print("\nTraining log summary:")
    print(json.dumps(log, indent=2))

    if not args.skip_eval and log.get("neural_trained"):
        print("\nGenerating docs/after_finetune.json...")
        after = evaluate_after_finetune(adapter_dir=args.output_dir, model_name=cfg.model_name)
        print(json.dumps(after, indent=2))


if __name__ == "__main__":
    main()
