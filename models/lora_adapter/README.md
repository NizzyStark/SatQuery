# SatQuery LoRA Adapter (Placeholder)

> **Note:** The `adapter_model.safetensors` currently in this directory was generated from an earlier CPU proxy placeholder (`QwenDecoderLayerProxy`) and is **not** compatible with real `Qwen/Qwen2.5-VL-3B-Instruct` weights.
> `satquery.vlm.VLMClient` automatically detects and skips this placeholder in real inference mode.

To replace it with a real fine-tuned adapter:
1. Run `notebooks/kaggle_satquery.ipynb` on a Kaggle T4 GPU.
2. Download `satquery_adapter.zip` and extract `models/lora_adapter/` here.
