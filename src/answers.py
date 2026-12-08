"""Answer parsing, canonical formatting and voting.

Canonical format (competition rules):
  * integer without separators: 1220
  * decimal with a dot, no trailing zeros: 17.7
  * fraction a/b in lowest terms: 9/10

The *value* always comes from the model (its text answer or the result of the
code it wrote). This module only normalizes how that value is written.
Whether a non-integer value is written as a decimal or as a fraction follows the
dataset convention: if the problem statement itself contains decimal numbers,
the answer is written as a decimal, otherwise as a fraction a/b.
"""
from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Iterable, Optional

DECIMAL_IN_TEXT = re.compile(r"\d[.,]\d")
_SPACES = "\u00a0\u202f\u2009 "


def statement_has_decimal(statement: str) -> bool:
    # "3,5" or "3.5" inside the statement (but not "1/2")
    return bool(DECIMAL_IN_TEXT.search(statement or ""))


def _only_2_and_5(n: int) -> bool:
    n = abs(n)
    for p in (2, 5):
        while n and n % p == 0:
            n //= p
    return n == 1


def fraction_to_decimal_str(fr: Fraction) -> str:
    """Exact decimal string for a fraction whose denominator has only 2 and 5."""
    d = Decimal(fr.numerator) / Decimal(fr.denominator)
    s = format(d.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def format_value(fr: Fraction, statement: str = "") -> str:
    if fr.denominator == 1:
        return str(fr.numerator)
    if statement_has_decimal(statement) and _only_2_and_5(fr.denominator):
        return fraction_to_decimal_str(fr)
    return f"{fr.numerator}/{fr.denominator}"


# ---------------------------------------------------------------- parsing

def value_to_fraction(v) -> Optional[Fraction]:
    """Convert a python value produced by model code into an exact Fraction."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, Fraction):
        return v
    if isinstance(v, int):
        return Fraction(v)
    if isinstance(v, float):
        if v != v or v in (float("inf"), float("-inf")):
            return None
        # floats come from decimal arithmetic -> kill binary noise
        d = Decimal(repr(round(v, 9)))
        if -d.as_tuple().exponent <= 7:
            return Fraction(d)
        # a recurring decimal such as 0.6666666667 -> 2/3
        lim = Fraction(v).limit_denominator(10000)
        if abs(float(lim) - v) < 1e-9:
            return lim
        return Fraction(d)
    if isinstance(v, Decimal):
        try:
            return Fraction(v)
        except (ValueError, InvalidOperation):
            return None
    if isinstance(v, str):
        return parse_number_text(v)
    # numpy scalars, sympy numbers, ...
    try:
        if hasattr(v, "p") and hasattr(v, "q"):  # sympy Rational
            return Fraction(int(v.p), int(v.q))
        return value_to_fraction(float(v)) if not float(v).is_integer() else Fraction(int(float(v)))
    except Exception:
        return None


_NUM = r"-?\d+(?:[ \u00a0\u202f\u2009]\d{3})*(?:[.,]\d+)?"
_RE_LATEX_FRAC = re.compile(r"\\[dt]?frac\{\s*(-?\d+)\s*\}\{\s*(\d+)\s*\}")
_RE_MIXED = re.compile(r"(?<![\d/.,])(-?\d+)\s+(\d+)\s*/\s*(\d+)(?![\d/])")
_RE_FRAC = re.compile(r"(?<![\d.,])(-?\d+)\s*/\s*(\d+)(?![\d/])")
_RE_NUM = re.compile(r"(?<![\d/])" + _NUM + r"(?![\d/])")


def _num_to_fraction(s: str) -> Optional[Fraction]:
    s = s.strip()
    for sp in _SPACES:
        s = s.replace(sp, "")
    s = s.replace(",", ".")
    try:
        return Fraction(Decimal(s))
    except (InvalidOperation, ValueError):
        return None


def _first_number(text: str) -> Optional[Fraction]:
    """First number (fraction / mixed / decimal / integer) in a short text."""
    text = text.replace("−", "-").replace("–", "-")
    text = _RE_LATEX_FRAC.sub(lambda m: f"{m.group(1)}/{m.group(2)}", text)
    text = text.replace("\\,", "").replace("{,}", ",")
    cands = []
    for m in _RE_MIXED.finditer(text):
        whole, a, b = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if b and a < b:
            sign = -1 if whole < 0 else 1
            cands.append((m.start(), Fraction(abs(whole) * b + a, b) * sign))
    for m in _RE_FRAC.finditer(text):
        if int(m.group(2)):
            cands.append((m.start(), Fraction(int(m.group(1)), int(m.group(2)))))
    for m in _RE_NUM.finditer(text):
        v = _num_to_fraction(m.group(0))
        if v is not None:
            cands.append((m.start(), v))
    if not cands:
        return None
    # earliest match; on equal start prefer mixed > fraction > number (insertion order)
    cands.sort(key=lambda t: t[0])
    return cands[0][1]


def parse_number_text(text: str) -> Optional[Fraction]:
    return _first_number(str(text))


_RE_ANS = re.compile(r"(?:Відповідь|Ответ|Answer)\s*[:：]?\s*\**\s*(.+)", re.IGNORECASE)


def extract_text_answer(text: str) -> Optional[Fraction]:
    """Answer from free text: last 'Відповідь: ...' line, else boxed, else last number."""
    if not text:
        return None
    text = text.replace("**", "")
    hits = _RE_ANS.findall(text)
    for h in reversed(hits):
        v = _first_number(h[:80])
        if v is not None:
            return v
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    for b in reversed(boxed):
        v = _first_number(b)
        if v is not None:
            return v
    # fallback: last number in the text
    nums = list(_RE_NUM.finditer(text.replace("−", "-")))
    fr = list(_RE_FRAC.finditer(text))
    last = None
    if nums:
        last = (nums[-1].start(), _num_to_fraction(nums[-1].group(0)))
    if fr and int(fr[-1].group(2)) and (last is None or fr[-1].start() >= last[0] - 10):
        last = (fr[-1].start(), Fraction(int(fr[-1].group(1)), int(fr[-1].group(2))))
    return last[1] if last else None


def canonical(v, statement: str = "") -> Optional[str]:
    fr = v if isinstance(v, Fraction) else value_to_fraction(v)
    if fr is None:
        return None
    return format_value(fr, statement)


def canonical_gold(ans: str) -> str:
    return str(ans).strip()


# ---------------------------------------------------------------- voting

def majority_vote(answers: Iterable[Optional[str]], default: str = "0") -> tuple[str, float]:
    """Most common non-empty answer; ties -> the one that appeared first."""
    answers = [a for a in answers]
    valid = [a for a in answers if a]
    if not valid:
        return default, 0.0
    cnt = Counter(valid)
    best_n = max(cnt.values())
    for a in valid:
        if cnt[a] == best_n:
            return a, best_n / len(answers)
    return valid[0], 0.0
