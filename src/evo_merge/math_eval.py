"""Exact GSM8K numerical extraction and verification (zero false substring matches)."""

from __future__ import annotations

import math
import re

_HASH_RE = re.compile(r"####\s*([^\n]+)")
_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_FRAC_RE = re.compile(r"(-?)\s*\\(?:d?frac)\s*\{\s*([-+]?\d+(?:\.\d+)?)\s*\}\s*\{\s*([-+]?\d+(?:\.\d+)?)\s*\}")


def _extract_last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def parse_number(text: str | None) -> float | None:
    if not isinstance(text, str) or not text.strip():
        return None
    cleaned = text.strip().replace("$", "").replace("€", "").replace("£", "")
    # Handle LaTeX fractions like \frac{3}{2} or -\frac{3}{2}
    fm = _FRAC_RE.fullmatch(cleaned.strip().rstrip("."))
    if fm:
        sign = -1.0 if fm.group(1) == "-" else 1.0
        num, den = float(fm.group(2)), float(fm.group(3))
        if den == 0.0:
            return None
        val = sign * (num / den)
        return val if math.isfinite(val) else None

    cleaned_no_pct = cleaned.replace("%", "").strip()
    matches = _NUM_RE.findall(cleaned_no_pct)
    if not matches:
        return None
    raw = matches[-1].replace(",", "")
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def extract_gsm8k_gold(answer_field: str) -> float | None:
    m = _HASH_RE.search(answer_field or "")
    if m:
        return parse_number(m.group(1))
    return parse_number(answer_field)


def extract_predicted_number(completion: str) -> float | None:
    if not isinstance(completion, str) or not completion.strip():
        return None
    # Strip <think>...</think> if closed so intermediate numbers inside reasoning don't dominate fallback
    body = completion
    close_idx = completion.rfind("</think>")
    if close_idx != -1:
        after = completion[close_idx + len("</think>") :].strip()
        if after:
            body = after

    boxed = _extract_last_boxed(body)
    if boxed is not None:
        val = parse_number(boxed)
        if val is not None:
            return val

    hm = _HASH_RE.findall(body)
    if hm:
        val = parse_number(hm[-1])
        if val is not None:
            return val

    return parse_number(body)


def is_math_correct(completion: str, gold: float | None, *, rel_tol: float = 1e-6) -> bool:
    if gold is None or not math.isfinite(gold):
        return False
    pred = extract_predicted_number(completion)
    if pred is None or not math.isfinite(pred):
        return False
    return abs(pred - gold) <= rel_tol * max(1.0, abs(gold))
