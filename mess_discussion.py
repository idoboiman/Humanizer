#!/usr/bin/env python3
"""
Scatter light human-mess transforms over discussion-post text.

Reads stdin, writes stdout. Pure stdlib — no model loads.

Transforms (RNG-planned, sparse, distributed):
  - comma splice / soft run-on / sentence merge
  - drop optional comma
  - fragment reply (appended short closer)
  - contraction + informal swap
  - soft lowercase after ?!
  - light typos (swap / double / adjacent miss)

No sentence-prefix hedges (tbh / kinda / sort of / etc.).

Usage:
  cat post.txt | python mess_discussion.py
  python mess_discussion.py --seed 42 < post.txt
  python mess_discussion.py --density 0.45 --typo-rate 0.12
"""

from __future__ import annotations

import argparse
import hashlib
import random
import re
import sys
from dataclasses import dataclass


SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
PARA_SPLIT = re.compile(r"\n\s*\n")
WORD_RE = re.compile(r"[A-Za-z]{4,}")
OPTIONAL_COMMA = re.compile(
    r"\b(?:Honestly|Overall|Basically|Actually|Clearly|Obviously|"
    r"Personally|Generally|Finally|Initially|Interestingly|"
    r"Additionally|However|Therefore|Meanwhile|Still|Also|"
    r"In fact|Of course|For example|For instance),",
    re.IGNORECASE,
)
PROTECTED = re.compile(
    r"""(?x)
    https?:// | www\. | \w+@\w+ |
    \b\d{4}\b | \b\d+[%]\b |
    "[^"]{3,}" | \u201c[^\u201d]{3,}\u201d
    """
)

INFORMAL_SWAPS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bHowever,\s+", re.I), "But "),
    (re.compile(r"\bTherefore,\s+", re.I), "So "),
    (re.compile(r"\bAdditionally,\s+", re.I), "Also "),
    (re.compile(r"\bFurthermore,\s+", re.I), "Also "),
    (re.compile(r"\bNevertheless,\s+", re.I), "Still "),
    (re.compile(r"\bIn conclusion,\s+", re.I), "Overall "),
    (re.compile(r"\bI believe\b", re.I), "I think"),
    (re.compile(r"\bI would argue\b", re.I), "I think"),
    (re.compile(r"\bit is important to note that\b", re.I), "note that"),
    (re.compile(r"\bdue to the fact that\b", re.I), "because"),
    (re.compile(r"\bin order to\b", re.I), "to"),
    (re.compile(r"\ba significant number of\b", re.I), "a lot of"),
]

CONTRACTIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bdo not\b", re.I), "don't"),
    (re.compile(r"\bdoes not\b", re.I), "doesn't"),
    (re.compile(r"\bdid not\b", re.I), "didn't"),
    (re.compile(r"\bis not\b", re.I), "isn't"),
    (re.compile(r"\bare not\b", re.I), "aren't"),
    (re.compile(r"\bwas not\b", re.I), "wasn't"),
    (re.compile(r"\bwere not\b", re.I), "weren't"),
    (re.compile(r"\bwill not\b", re.I), "won't"),
    (re.compile(r"\bcannot\b", re.I), "can't"),
    (re.compile(r"\bcould not\b", re.I), "couldn't"),
    (re.compile(r"\bwould not\b", re.I), "wouldn't"),
    (re.compile(r"\bshould not\b", re.I), "shouldn't"),
    (re.compile(r"\bit is\b", re.I), "it's"),
    (re.compile(r"\bthat is\b", re.I), "that's"),
    (re.compile(r"\bthere is\b", re.I), "there's"),
    (re.compile(r"\bI am\b"), "I'm"),
    (re.compile(r"\byou are\b", re.I), "you're"),
    (re.compile(r"\bwe are\b", re.I), "we're"),
    (re.compile(r"\bthey are\b", re.I), "they're"),
    (re.compile(r"\bI have\b"), "I've"),
    (re.compile(r"\bI will\b"), "I'll"),
]

FRAGMENTS = [
    "At least for me.",
    "Not sure though.",
    "Just my take.",
    "Or something like that.",
    "Anyway.",
    "Hard to say.",
]

COMMON_TYPOS: dict[str, list[str]] = {
    "the": ["teh"],
    "their": ["thier"],
    "there": ["tehre"],
    "because": ["becuase", "becasue"],
    "receive": ["recieve"],
    "which": ["whihc", "wich"],
    "with": ["wiht"],
    "would": ["woudl", "owuld"],
    "should": ["shoudl"],
    "people": ["poeple", "peopel"],
    "something": ["someting", "somehting"],
    "different": ["diferent", "diffrent"],
    "interesting": ["intresting", "intersting"],
    "definitely": ["definately", "definitly"],
    "necessary": ["neccessary", "necesary"],
    "occurrence": ["occurence"],
    "a lot": ["alot"],
    "until": ["untill"],
    "tomorrow": ["tommorow", "tommorrow"],
    "friend": ["freind"],
    "believe": ["beleive"],
    "achieve": ["acheive"],
    "weird": ["wierd"],
    "really": ["realy"],
    "probably": ["prolly", "probly"],
    "though": ["tho"],
    "through": ["throught", "thru"],
    "about": ["abot", "abuot"],
    "before": ["befor"],
    "between": ["betwen"],
    "important": ["importnat", "importent"],
    "argument": ["arguement"],
    "environment": ["enviroment"],
    "experience": ["experiance", "expereince"],
}


@dataclass
class Unit:
    kind: str  # "sent" | "break"
    text: str


def split_units(text: str) -> list[Unit]:
    text = text.strip()
    if not text:
        return []
    units: list[Unit] = []
    paragraphs = PARA_SPLIT.split(text)
    for i, para in enumerate(paragraphs):
        para = para.strip()
        if not para:
            continue
        para = re.sub(r"\s*\n\s*", " ", para)
        sentences = _split_sentences(para)
        for s in sentences:
            units.append(Unit("sent", s.strip()))
        if i < len(paragraphs) - 1:
            units.append(Unit("break", "\n\n"))
    return units


def _split_sentences(para: str) -> list[str]:
    if not para:
        return []
    out: list[str] = []
    start = 0
    for m in SENT_END.finditer(para):
        chunk = para[start : m.start()].strip()
        if chunk:
            out.append(chunk)
        start = m.end()
    tail = para[start:].strip()
    if tail:
        out.append(tail)
    return out or [para]


def assemble(units: list[Unit]) -> str:
    chunks: list[str] = []
    buf: list[str] = []
    for u in units:
        if u.kind == "break":
            if buf:
                chunks.append(" ".join(buf))
                buf = []
            chunks.append("\n\n")
        else:
            buf.append(u.text)
    if buf:
        chunks.append(" ".join(buf))
    return "".join(chunks).strip()


def word_count(s: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", s))


def is_eligible(s: str, *, min_w: int = 4, max_w: int = 40) -> bool:
    if PROTECTED.search(s):
        return False
    w = word_count(s)
    return min_w <= w <= max_w


def ends_with_sentence_punct(s: str) -> bool:
    return bool(re.search(r'[.!?]"?$', s.rstrip()))


def strip_end_punct(s: str) -> str:
    return re.sub(r'([.!?])"?$', "", s.rstrip()).rstrip()


def lowercase_first_alpha(s: str) -> str:
    chars = list(s)
    for i, ch in enumerate(chars):
        if ch.isalpha():
            chars[i] = ch.lower()
            break
    return "".join(chars)


def match_case(sample: str, replacement: str) -> str:
    if sample.isupper():
        return replacement.upper()
    if sample[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def apply_contraction(s: str, rng: random.Random) -> str | None:
    hits = [(p, r) for p, r in CONTRACTIONS if p.search(s)]
    if not hits:
        return None
    pat, repl = rng.choice(hits)

    def _sub(m: re.Match[str]) -> str:
        return match_case(m.group(0), repl)

    return pat.sub(_sub, s, count=1)


def apply_informal_swap(s: str, rng: random.Random) -> str | None:
    hits = [(p, r) for p, r in INFORMAL_SWAPS if p.search(s)]
    if not hits:
        return None
    pat, repl = rng.choice(hits)
    return pat.sub(repl, s, count=1)


def apply_drop_comma(s: str) -> str | None:
    m = OPTIONAL_COMMA.search(s)
    if not m:
        return None
    return s[: m.end() - 1] + s[m.end() :]


def apply_typo(s: str, rng: random.Random) -> str | None:
    # Prefer common misspellings
    lowered = s.lower()
    candidates: list[tuple[str, str]] = []
    for correct, wrongs in COMMON_TYPOS.items():
        if correct in lowered:
            for m in re.finditer(re.escape(correct), s, flags=re.I):
                candidates.append((m.group(0), rng.choice(wrongs)))
    if candidates and rng.random() < 0.7:
        original, typo = rng.choice(candidates)
        typo_cased = match_case(original, typo)
        return s.replace(original, typo_cased, 1)

    # Mechanical slip: swap / double / drop adjacent letter in a mid-length word
    words = list(WORD_RE.finditer(s))
    pool = [m for m in words if m.start() > 0 and 4 <= len(m.group()) <= 12]
    if not pool:
        pool = [m for m in words if 5 <= len(m.group()) <= 12]
    if not pool:
        return None
    m = rng.choice(pool)
    word = m.group()
    chars = list(word)
    mode = rng.choice(["swap", "swap", "double", "drop"])
    if mode == "swap" and len(chars) >= 4:
        i = rng.randint(1, len(chars) - 2)
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
    elif mode == "double" and len(chars) >= 4:
        i = rng.randint(1, len(chars) - 2)
        chars.insert(i, chars[i])
    else:
        if len(chars) < 5:
            return None
        i = rng.randint(1, len(chars) - 2)
        chars.pop(i)
    new_word = "".join(chars)
    if new_word.lower() == word.lower():
        return None
    return s[: m.start()] + new_word + s[m.end() :]


def apply_fragment(s: str, rng: random.Random) -> str | None:
    if not ends_with_sentence_punct(s):
        return None
    if word_count(s) < 8:
        return None
    frag = rng.choice(FRAGMENTS)
    return f"{s.rstrip()} {frag}"


def apply_case_soft(s: str) -> str | None:
    if not s or not s[0].isupper():
        return None
    if word_count(s) > 18:
        return None
    return lowercase_first_alpha(s)


def _strip_leading_transition(s: str) -> str:
    """Drop a leading However,/Therefore,/… so joins don't become 'and however,'."""
    return re.sub(
        r"^(?:However|Therefore|Additionally|Furthermore|Nevertheless|"
        r"Moreover|Meanwhile|Overall|Also|Still|Thus|Hence),\s+",
        "",
        s,
        count=1,
        flags=re.I,
    )


def try_boundary_join(
    a: str,
    b: str,
    rng: random.Random,
    mode: str,
) -> tuple[str, str] | None:
    """Join sentence a with b; returns (joined, "") or None."""
    if not ends_with_sentence_punct(a):
        return None
    if not is_eligible(a, min_w=4, max_w=28) or not is_eligible(b, min_w=4, max_w=28):
        return None
    left = strip_end_punct(a)
    right = _strip_leading_transition(b.strip())
    right_body = lowercase_first_alpha(right)

    if mode == "splice":
        joined = f"{left}, {right_body}"
    elif mode == "runon":
        conj = rng.choice(["and", "so", "but"])
        joined = f"{left} {conj} {right_body}"
    else:  # merge
        joined = f"{left} and {right_body}"

    if word_count(joined) > 55:
        return None
    return joined, ""


TRANSFORM_WEIGHTS = {
    "splice": 24,
    "runon": 20,
    "merge": 12,
    "drop_comma": 14,
    "informal": 12,
    "contraction": 12,
    "fragment": 8,
    "typo": 16,
    "case_soft": 4,
}


def weighted_choice(rng: random.Random, weights: dict[str, int], banned: set[str]) -> str:
    items = [(k, w) for k, w in weights.items() if k not in banned and w > 0]
    if not items:
        items = list(weights.items())
    keys, ws = zip(*items)
    return rng.choices(keys, weights=ws, k=1)[0]


def mess_text(
    text: str,
    *,
    rng: random.Random,
    density: float = 0.42,
    typo_rate: float = 0.14,
    skip_noop_chance: float = 0.12,
) -> str:
    units = split_units(text)
    sent_idxs = [i for i, u in enumerate(units) if u.kind == "sent"]
    if len(sent_idxs) < 1:
        return text.strip()

    if rng.random() < skip_noop_chance:
        return assemble(units)

    # Per-run weight tweak for typos
    weights = dict(TRANSFORM_WEIGHTS)
    weights["typo"] = max(1, int(round(TRANSFORM_WEIGHTS["typo"] * (typo_rate / 0.14))))

    n = len(sent_idxs)
    target = max(1, int(round(n * density))) if n >= 2 else 1
    target = min(target, n)

    # Candidate order: shuffle, but often skip index 0 opener
    order = list(range(n))
    rng.shuffle(order)
    if n > 2 and rng.random() < 0.55 and 0 in order:
        order.remove(0)
        order.append(0)

    used_types: list[str] = []
    touched: set[int] = set()
    consumed: set[int] = set()  # sentence slots emptied by joins
    edits = 0

    for local_i in order:
        if edits >= target:
            break
        if local_i in consumed or local_i in touched:
            continue
        # avoid adjacent same-type clustering via neighbor touch + type ban
        if local_i - 1 in touched and rng.random() < 0.35:
            continue

        ui = sent_idxs[local_i]
        s = units[ui].text
        if not is_eligible(s) and local_i + 1 not in range(n):
            continue

        banned: set[str] = set()
        if used_types:
            last = used_types[-1]
            banned.add(last)
            # limit any single type to ~40% of edits
            for t, c in _counts(used_types).items():
                if c / max(1, edits) >= 0.4 and edits >= 2:
                    banned.add(t)

        # boundary ops need a next sentence in same paragraph
        can_join = False
        next_local = local_i + 1
        if next_local < n and next_local not in consumed and next_local not in touched:
            uj = sent_idxs[next_local]
            # same paragraph: no break between
            if all(units[k].kind == "sent" for k in range(ui, uj + 1)):
                can_join = True

        pick_banned = set(banned)
        if not can_join:
            pick_banned.update({"splice", "runon", "merge"})
        if not ends_with_sentence_punct(s):
            pick_banned.update({"splice", "runon", "merge", "fragment"})

        kind = weighted_choice(rng, weights, pick_banned)
        new_s: str | None = None
        joined_next = False

        if kind in {"splice", "runon", "merge"} and can_join:
            b = units[sent_idxs[next_local]].text
            result = try_boundary_join(s, b, rng, kind)
            if result:
                new_s, _ = result
                joined_next = True
        elif kind == "drop_comma":
            new_s = apply_drop_comma(s)
        elif kind == "informal":
            new_s = apply_informal_swap(s, rng)
        elif kind == "contraction":
            new_s = apply_contraction(s, rng)
        elif kind == "fragment":
            new_s = apply_fragment(s, rng)
        elif kind == "typo":
            new_s = apply_typo(s, rng)
        elif kind == "case_soft":
            # only after previous ended with ?! if possible
            if local_i > 0:
                prev = units[sent_idxs[local_i - 1]].text
                if prev.rstrip().endswith(("?", "!")):
                    new_s = apply_case_soft(s)
            if new_s is None and rng.random() < 0.25:
                new_s = apply_case_soft(s)

        if new_s is None or new_s == s:
            # fallback: try typo or contraction
            for fallback in ("typo", "contraction", "drop_comma", "informal"):
                if fallback in banned and edits:
                    continue
                if fallback == "typo":
                    new_s = apply_typo(s, rng)
                elif fallback == "contraction":
                    new_s = apply_contraction(s, rng)
                elif fallback == "drop_comma":
                    new_s = apply_drop_comma(s)
                else:
                    new_s = apply_informal_swap(s, rng)
                if new_s and new_s != s:
                    kind = fallback
                    break
            if new_s is None or new_s == s:
                continue

        units[ui].text = new_s
        touched.add(local_i)
        used_types.append(kind)
        edits += 1

        if joined_next:
            # blank out next sentence; mark consumed
            units[sent_idxs[next_local]].text = ""
            consumed.add(next_local)
            touched.add(next_local)

    # Drop emptied sentences from assembly
    final_units = [u for u in units if not (u.kind == "sent" and not u.text.strip())]
    return assemble(final_units)


def _counts(items: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return out


def seed_from_text(text: str, explicit: int | None) -> int:
    if explicit is not None:
        return explicit
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % (2**31 - 1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scatter human-mess transforms over discussion-post text (stdin → stdout)."
    )
    parser.add_argument("--seed", type=int, default=None, help="RNG seed (default: hash of input)")
    parser.add_argument(
        "--density",
        type=float,
        default=0.42,
        help="Fraction of sentences to touch (default 0.42)",
    )
    parser.add_argument(
        "--typo-rate",
        type=float,
        default=0.14,
        help="Relative typo weight scale (default 0.14)",
    )
    parser.add_argument(
        "--always",
        action="store_true",
        help="Never no-op (skip the empty-plan chance)",
    )
    args = parser.parse_args()

    raw = sys.stdin.read()
    if not raw.strip():
        return

    seed = seed_from_text(raw, args.seed)
    rng = random.Random(seed)
    out = mess_text(
        raw,
        rng=rng,
        density=max(0.05, min(0.95, args.density)),
        typo_rate=max(0.0, min(1.0, args.typo_rate)),
        skip_noop_chance=0.0 if args.always else 0.12,
    )
    sys.stdout.write(out)
    if not out.endswith("\n"):
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
