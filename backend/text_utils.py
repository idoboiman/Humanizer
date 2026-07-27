"""Shared text utilities for Humanizer."""

from __future__ import annotations

import re

import nltk
import torch


def ensure_nltk() -> None:
    for resource in (
        "tokenizers/punkt_tab",
        "tokenizers/punkt",
        "corpora/wordnet",
        "corpora/omw-1.4",
    ):
        try:
            nltk.data.find(resource)
        except LookupError:
            name = resource.split("/")[-1]
            nltk.download(name, quiet=True)


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences, preserving paragraph breaks as markers."""
    ensure_nltk()
    text = text.strip()
    if not text:
        return []

    paragraphs = re.split(r"\n\s*\n", text)
    sentences: list[str] = []
    for i, para in enumerate(paragraphs):
        para = para.strip()
        if not para:
            continue
        para = re.sub(r"\s*\n\s*", " ", para)
        for sent in nltk.sent_tokenize(para):
            cleaned = sent.strip()
            if cleaned:
                sentences.append(cleaned)
        if i < len(paragraphs) - 1:
            sentences.append("\n\n")
    return sentences


def strip_em_dashes(text: str) -> str:
    """Replace em/en dashes and double-hyphens with commas."""
    text = re.sub(r"\s*[—–―]\s*", ", ", text)
    text = re.sub(r"\s+--\s+", ", ", text)
    text = re.sub(r"(?<=\w)[—–―](?=\w)", ", ", text)
    text = re.sub(r"(?<=\w)--(?=\w)", ", ", text)
    text = re.sub(r",\s*,+", ",", text)
    text = re.sub(r"\s+,", ",", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", text))


def assemble_sentences(assembled: list[str]) -> str:
    result_chunks: list[str] = []
    buffer: list[str] = []
    for item in assembled:
        if item == "\n\n":
            if buffer:
                result_chunks.append(" ".join(buffer))
                buffer = []
            result_chunks.append("\n\n")
        else:
            buffer.append(item)
    if buffer:
        result_chunks.append(" ".join(buffer))
    return "".join(result_chunks).strip()
