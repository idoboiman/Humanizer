"""Sentence-level paraphrasing with humarin/chatgpt_paraphraser_on_T5_base."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import nltk
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_ID = "humarin/chatgpt_paraphraser_on_T5_base"


def _ensure_nltk() -> None:
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@lru_cache(maxsize=1)
def load_model() -> tuple[Any, Any, str]:
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    model.to(device)
    model.eval()
    return tokenizer, model, device


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences, preserving paragraph structure as markers."""
    _ensure_nltk()
    text = text.strip()
    if not text:
        return []

    paragraphs = re.split(r"\n\s*\n", text)
    sentences: list[str] = []
    for i, para in enumerate(paragraphs):
        para = para.strip()
        if not para:
            continue
        # Collapse single newlines inside a paragraph
        para = re.sub(r"\s*\n\s*", " ", para)
        for sent in nltk.sent_tokenize(para):
            cleaned = sent.strip()
            if cleaned:
                sentences.append(cleaned)
        if i < len(paragraphs) - 1:
            sentences.append("\n\n")
    return sentences


def strip_em_dashes(text: str) -> str:
    """Replace em/en dashes and double-hyphens with commas (never leave — in output)."""
    # spaced dash variants → comma
    text = re.sub(r"\s*[—–―]\s*", ", ", text)
    text = re.sub(r"\s+--\s+", ", ", text)
    # bare dash stuck to words: word—word → word, word
    text = re.sub(r"(?<=\w)[—–―](?=\w)", ", ", text)
    text = re.sub(r"(?<=\w)--(?=\w)", ", ", text)
    # tidy leftover punctuation / spaces
    text = re.sub(r",\s*,+", ",", text)
    text = re.sub(r"\s+,", ",", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def paraphrase_sentence(
    sentence: str,
    *,
    num_return_sequences: int = 5,
    max_length: int = 128,
    no_em_dashes: bool = True,
    use_sampling: bool = False,
    temperature: float = 0.9,
) -> list[str]:
    tokenizer, model, device = load_model()

    encoded = tokenizer(
        f"paraphrase: {sentence}",
        return_tensors="pt",
        padding="longest",
        max_length=max_length,
        truncation=True,
    )
    input_ids = encoded.input_ids.to(device)

    with torch.inference_mode():
        if use_sampling:
            outputs = model.generate(
                input_ids,
                do_sample=True,
                temperature=temperature,
                top_p=0.92,
                top_k=50,
                repetition_penalty=2.0,
                num_return_sequences=num_return_sequences,
                no_repeat_ngram_size=2,
                max_length=max_length,
            )
        else:
            try:
                outputs = model.generate(
                    input_ids,
                    temperature=0.7,
                    repetition_penalty=10.0,
                    num_return_sequences=num_return_sequences,
                    no_repeat_ngram_size=2,
                    num_beams=num_return_sequences,
                    num_beam_groups=num_return_sequences,
                    max_length=max_length,
                    diversity_penalty=3.0,
                    trust_remote_code=True,
                )
            except Exception:
                outputs = model.generate(
                    input_ids,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.95,
                    repetition_penalty=2.5,
                    num_return_sequences=num_return_sequences,
                    no_repeat_ngram_size=2,
                    max_length=max_length,
                )

    options = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for opt in options:
        cleaned = opt.strip()
        if no_em_dashes:
            cleaned = strip_em_dashes(cleaned)
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            unique.append(cleaned)
    if not unique:
        fallback = strip_em_dashes(sentence) if no_em_dashes else sentence
        unique = [fallback]
    return unique


def humanize_text(
    text: str,
    *,
    num_options: int = 5,
    seed: int | None = None,
    no_em_dashes: bool = True,
) -> dict[str, Any]:
    """Deprecated entrypoint: use backend.loop.humanize_text."""
    from backend.loop import humanize_text as _loop

    return _loop(
        text,
        num_options=num_options,
        seed=seed,
        no_em_dashes=no_em_dashes,
    )
