"""Adversarial humanize loop: paraphrase until the local detector scores low."""

from __future__ import annotations

import random
import threading
from collections.abc import Callable, Iterator
from typing import Any

from backend.detectors import (
    DETECTORS,
    combined_risk,
    load_detectors,
    passes_threshold,
    score_text,
)
from backend.paraphraser import (
    MODEL_ID,
    paraphrase_sentence,
    pick_device,
    split_into_sentences,
    strip_em_dashes,
)


def assemble(parts: list[str]) -> str:
    result_chunks: list[str] = []
    buffer: list[str] = []
    for item in parts:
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


def _finalize_doc(parts: list[str], no_em_dashes: bool) -> str:
    doc = assemble(parts)
    if no_em_dashes:
        doc = strip_em_dashes(doc)
    return doc


def _generate_candidates(
    sentence: str,
    *,
    batch_size: int,
    rounds: int,
    no_em_dashes: bool,
    rng: random.Random,
) -> list[str]:
    """Produce many diverse paraphrases via repeated sampling batches."""
    seen: set[str] = {sentence.strip().lower()}
    out: list[str] = [sentence]
    for _ in range(rounds):
        batch = paraphrase_sentence(
            sentence,
            num_return_sequences=batch_size,
            no_em_dashes=no_em_dashes,
            use_sampling=True,
            temperature=0.85 + rng.random() * 0.35,
        )
        for cand in batch:
            key = cand.strip().lower()
            if key and key not in seen:
                seen.add(key)
                out.append(cand)
        beam = paraphrase_sentence(
            sentence,
            num_return_sequences=min(5, batch_size),
            no_em_dashes=no_em_dashes,
            use_sampling=False,
        )
        for cand in beam:
            key = cand.strip().lower()
            if key and key not in seen:
                seen.add(key)
                out.append(cand)
    return out


def _build_result(
    *,
    text: str,
    best_parts: list[str],
    sentence_logs: list[dict[str, Any]],
    initial_scores: dict[str, float],
    best_scores: dict[str, float],
    history: list[dict[str, Any]],
    no_em_dashes: bool,
    target_ai_score: float,
    stopped_early: bool = False,
) -> dict[str, Any]:
    result = _finalize_doc(best_parts, no_em_dashes)
    final_scores = score_text(result)
    for log in sentence_logs:
        if "top_options" not in log:
            log["top_options"] = [
                {
                    "text": log["chosen"],
                    "scores": final_scores,
                    "risk": combined_risk(final_scores),
                }
            ]
    return {
        "original": text,
        "result": result,
        "sentences": sentence_logs,
        "device": pick_device(),
        "model": MODEL_ID,
        "no_em_dashes": no_em_dashes,
        "detectors": [
            {"id": d["id"], "name": d["name"], "model_id": d["model_id"]} for d in DETECTORS
        ],
        "initial_scores": initial_scores,
        "final_scores": final_scores,
        "best_scores": best_scores,
        "target_ai_score": target_ai_score,
        "passed": passes_threshold(final_scores, target_ai_score),
        "history": history,
        "rounds_run": len(history),
        "stopped_early": stopped_early,
    }


def iter_humanize(
    text: str,
    *,
    num_options: int = 8,
    seed: int | None = None,
    no_em_dashes: bool = True,
    target_ai_score: float = 0.15,
    max_rounds: int = 50,
    candidate_rounds: int = 2,
    should_cancel: Callable[[], bool] | None = None,
) -> Iterator[dict[str, Any]]:
    """
    Yield progress events, then a final event.
    Progress: {type: progress, round, max_rounds, scores, best_scores, best_result, ...}
    Final:    {type: final, ...full result...}
    """
    cancel = should_cancel or (lambda: False)
    rng = random.Random(seed)
    load_detectors()

    parts = split_into_sentences(text)
    sentence_idxs = [i for i, p in enumerate(parts) if p != "\n\n"]
    current = list(parts)

    history: list[dict[str, Any]] = []
    sentence_logs: list[dict[str, Any]] = [
        {
            "original": parts[i],
            "chosen": parts[i],
            "candidates_tried": 0,
            "rounds_updated": 0,
        }
        for i in sentence_idxs
    ]
    idx_to_log = {si: li for li, si in enumerate(sentence_idxs)}

    initial_doc = _finalize_doc(current, no_em_dashes)
    initial_scores = score_text(initial_doc)

    best_parts = list(current)
    best_scores = dict(initial_scores)
    best_risk = combined_risk(best_scores)
    best_result = initial_doc

    def emit_progress(round_i: int, scores: dict[str, float], *, status: str = "running") -> dict[str, Any]:
        return {
            "type": "progress",
            "status": status,
            "round": round_i + 1,
            "max_rounds": max_rounds,
            "scores": scores,
            "best_scores": dict(best_scores),
            "best_risk": best_risk,
            "best_result": best_result,
            "target_ai_score": target_ai_score,
            "passed": passes_threshold(scores, target_ai_score),
            "detectors": [
                {"id": d["id"], "name": d["name"]} for d in DETECTORS
            ],
        }

    yield {
        "type": "progress",
        "status": "started",
        "round": 0,
        "max_rounds": max_rounds,
        "scores": initial_scores,
        "best_scores": dict(best_scores),
        "best_risk": best_risk,
        "best_result": best_result,
        "target_ai_score": target_ai_score,
        "passed": passes_threshold(initial_scores, target_ai_score),
        "detectors": [{"id": d["id"], "name": d["name"]} for d in DETECTORS],
    }

    stopped_early = False

    for round_i in range(max_rounds):
        if cancel():
            stopped_early = True
            break

        doc = _finalize_doc(current, no_em_dashes)
        scores = score_text(doc)
        risk = combined_risk(scores)
        history.append({"round": round_i, "scores": scores, "risk": risk})

        if risk < best_risk or (
            risk == best_risk and passes_threshold(scores, target_ai_score)
        ):
            best_parts = list(current)
            best_scores = dict(scores)
            best_risk = risk
            best_result = doc

        yield emit_progress(round_i, scores)

        if passes_threshold(scores, target_ai_score):
            best_parts = list(current)
            best_scores = dict(scores)
            best_risk = risk
            best_result = doc
            break

        if cancel():
            stopped_early = True
            break

        ranked: list[tuple[float, int]] = []
        for si in sentence_idxs:
            if cancel():
                break
            s_scores = score_text(current[si])
            ranked.append((combined_risk(s_scores), si))
        if cancel():
            stopped_early = True
            break
        ranked.sort(reverse=True)

        improved = False
        for _, si in ranked[: max(1, (len(ranked) + 1) // 2)]:
            if cancel():
                stopped_early = True
                break
            original_sent = current[si]
            candidates = _generate_candidates(
                original_sent,
                batch_size=num_options,
                rounds=candidate_rounds,
                no_em_dashes=no_em_dashes,
                rng=rng,
            )
            log = sentence_logs[idx_to_log[si]]
            log["candidates_tried"] += len(candidates)

            local_best = original_sent
            local_best_risk = risk
            local_best_scores = scores
            tried_options: list[dict[str, Any]] = []

            for cand in candidates:
                if cancel():
                    stopped_early = True
                    break
                trial = list(current)
                trial[si] = cand
                trial_doc = _finalize_doc(trial, no_em_dashes)
                trial_scores = score_text(trial_doc)
                trial_risk = combined_risk(trial_scores)
                tried_options.append(
                    {"text": cand, "scores": trial_scores, "risk": trial_risk}
                )
                if trial_risk < local_best_risk or (
                    trial_risk == local_best_risk
                    and sum(trial_scores.values()) < sum(local_best_scores.values())
                ):
                    local_best = cand
                    local_best_risk = trial_risk
                    local_best_scores = trial_scores

            if stopped_early:
                break

            if local_best != original_sent and local_best_risk <= risk:
                current[si] = local_best
                risk = local_best_risk
                scores = local_best_scores
                improved = True
                log["chosen"] = local_best
                log["rounds_updated"] += 1
                log["last_scores"] = local_best_scores
                tried_options.sort(key=lambda x: x["risk"])
                log["top_options"] = tried_options[:5]
                trial_doc = _finalize_doc(current, no_em_dashes)
                if risk < best_risk:
                    best_parts = list(current)
                    best_scores = dict(scores)
                    best_risk = risk
                    best_result = trial_doc
                yield emit_progress(round_i, scores, status="candidate")

        if stopped_early:
            break

        if not improved:
            for _, si in ranked:
                if cancel():
                    stopped_early = True
                    break
                candidates = _generate_candidates(
                    current[si],
                    batch_size=max(num_options, 10),
                    rounds=candidate_rounds + 2,
                    no_em_dashes=no_em_dashes,
                    rng=rng,
                )
                log = sentence_logs[idx_to_log[si]]
                log["candidates_tried"] += len(candidates)
                best_cand = current[si]
                best_cand_risk = risk
                best_cand_scores = scores
                for cand in candidates:
                    if cancel():
                        stopped_early = True
                        break
                    trial = list(current)
                    trial[si] = cand
                    trial_doc = _finalize_doc(trial, no_em_dashes)
                    trial_scores = score_text(trial_doc)
                    trial_risk = combined_risk(trial_scores)
                    if trial_risk < best_cand_risk:
                        best_cand = cand
                        best_cand_risk = trial_risk
                        best_cand_scores = trial_scores
                if stopped_early:
                    break
                if best_cand != current[si]:
                    current[si] = best_cand
                    risk = best_cand_risk
                    scores = best_cand_scores
                    log["chosen"] = best_cand
                    log["rounds_updated"] += 1
                    improved = True
                    if risk < best_risk:
                        best_parts = list(current)
                        best_scores = dict(scores)
                        best_risk = risk
                        best_result = _finalize_doc(current, no_em_dashes)
                    yield emit_progress(round_i, scores, status="candidate")
                    if passes_threshold(scores, target_ai_score):
                        break

        if stopped_early:
            break

        if combined_risk(scores) < best_risk:
            best_parts = list(current)
            best_scores = dict(scores)
            best_risk = combined_risk(scores)
            best_result = _finalize_doc(current, no_em_dashes)

        if passes_threshold(scores, target_ai_score):
            best_parts = list(current)
            best_scores = dict(scores)
            best_result = _finalize_doc(current, no_em_dashes)
            break

    final = _build_result(
        text=text,
        best_parts=best_parts,
        sentence_logs=sentence_logs,
        initial_scores=initial_scores,
        best_scores=best_scores,
        history=history,
        no_em_dashes=no_em_dashes,
        target_ai_score=target_ai_score,
        stopped_early=stopped_early,
    )
    yield {"type": "final", **final}


def humanize_text(
    text: str,
    *,
    num_options: int = 8,
    seed: int | None = None,
    no_em_dashes: bool = True,
    target_ai_score: float = 0.15,
    max_rounds: int = 50,
    candidate_rounds: int = 2,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    should_cancel = (lambda: cancel_event.is_set()) if cancel_event else None
    final: dict[str, Any] | None = None
    for event in iter_humanize(
        text,
        num_options=num_options,
        seed=seed,
        no_em_dashes=no_em_dashes,
        target_ai_score=target_ai_score,
        max_rounds=max_rounds,
        candidate_rounds=candidate_rounds,
        should_cancel=should_cancel,
    ):
        if event.get("type") == "final":
            final = {k: v for k, v in event.items() if k != "type"}
    if final is None:
        raise RuntimeError("Humanize produced no result")
    return final
