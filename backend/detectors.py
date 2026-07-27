"""
Local AI detector used only as a scorer:

Desklib AI Text Detector v1.01 (DeBERTa-v3-large, RAID leaderboard)
https://huggingface.co/desklib/ai-text-detector-v1.01
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
import torch.nn as nn
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    PreTrainedModel,
)

from backend.paraphraser import pick_device

DESKLIB_ID = "desklib/ai-text-detector-v1.01"

DETECTORS: list[dict[str, str]] = [
    {
        "id": "desklib",
        "name": "Desklib",
        "model_id": DESKLIB_ID,
    },
]


class DesklibAIDetectionModel(PreTrainedModel):
    """Custom head from the Desklib model card (mean-pool + linear logit)."""

    config_class = AutoConfig
    all_tied_weights_keys: dict = {}

    def __init__(self, config):
        super().__init__(config)
        self.model = AutoModel.from_config(config)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    def forward(self, input_ids, attention_mask=None, labels=None):
        outputs = self.model(input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs[0]
        input_mask_expanded = (
            attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        )
        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, dim=1)
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        pooled_output = sum_embeddings / sum_mask
        logits = self.classifier(pooled_output)
        loss = None
        if labels is not None:
            loss = nn.BCEWithLogitsLoss()(logits.view(-1), labels.float())
        out: dict[str, Any] = {"logits": logits}
        if loss is not None:
            out["loss"] = loss
        return out


@lru_cache(maxsize=1)
def load_desklib() -> dict[str, Any]:
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(DESKLIB_ID)
    config = AutoConfig.from_pretrained(DESKLIB_ID)
    model = DesklibAIDetectionModel(config)
    weights_path = hf_hub_download(DESKLIB_ID, "model.safetensors")
    state = load_file(weights_path)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"Desklib missing weights: {missing[:8]}")
    if unexpected:
        raise RuntimeError(f"Desklib unexpected weights: {unexpected[:8]}")
    model.to(device)
    model.eval()
    return {"tokenizer": tokenizer, "model": model, "device": device}


@lru_cache(maxsize=1)
def load_detectors() -> list[dict[str, Any]]:
    """Warm the detector; returns metadata handles."""
    load_desklib()
    return [dict(d) for d in DETECTORS]


def score_desklib(text: str, *, max_length: int = 768) -> float:
    bundle = load_desklib()
    tokenizer = bundle["tokenizer"]
    model = bundle["model"]
    device = bundle["device"]
    encoded = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    with torch.inference_mode():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probability = torch.sigmoid(outputs["logits"].float()).item()
    return float(probability)


def score_text(text: str, *, max_length: int = 768) -> dict[str, float]:
    """
    AI-likelihood in [0, 1] for each detector (1.0 = definitely AI).
    """
    text = (text or "").strip()
    if not text:
        return {"desklib": 0.0}

    return {"desklib": score_desklib(text, max_length=max_length)}


def combined_risk(scores: dict[str, float]) -> float:
    if not scores:
        return 0.0
    return max(scores.values())


def passes_threshold(scores: dict[str, float], threshold: float) -> bool:
    return all(v <= threshold for v in scores.values())
