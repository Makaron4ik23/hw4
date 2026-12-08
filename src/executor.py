"""Tool use: execute Python code written by the model and read its `answer`.

The model writes the program; we only run it. The execution environment
pre-imports `math` and `Fraction` and replaces the built-in `round` with the
school rule (halves are rounded up), because Python's built-in `round` uses
banker's rounding (round(2500, -3) == 2000), which is not how rounding is
taught in school. Every snippet runs in a separate subprocess with a timeout.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from typing import Optional

_RUNNER = r'''
import sys, json, io, contextlib, math
from fractions import Fraction
from decimal import Decimal, ROUND_HALF_UP
from math import gcd, lcm, floor, ceil, sqrt, isqrt

def round(x, ndigits=None):
    """School rounding: halves go up (away from zero)."""
    d = Decimal(str(x)) if not isinstance(x, Fraction) else Decimal(x.numerator) / Decimal(x.denominator)
    n = 0 if ndigits is None else int(ndigits)
    q = Decimal(1).scaleb(-n)
    r = d.quantize(q, rounding=ROUND_HALF_UP) if n >= 0 else (d / q).quantize(Decimal(1), rounding=ROUND_HALF_UP) * q
    if ndigits is None or n <= 0:
        return int(r)
    return float(r)

def input(*a, **k):
    raise RuntimeError("input() is not allowed")

code = sys.stdin.read()
g = {"__name__": "__main__", "math": math, "Fraction": Fraction, "Decimal": Decimal,
     "round": round, "input": input, "gcd": gcd, "lcm": lcm, "floor": floor,
     "ceil": ceil, "sqrt": sqrt, "isqrt": isqrt}
buf = io.StringIO()
res = {"ok": False}
try:
    with contextlib.redirect_stdout(buf):
        exec(compile(code, "<model>", "exec"), g)
    ans = g.get("answer", g.get("result", g.get("ans")))
    if isinstance(ans, bool):
        ans = None
    if isinstance(ans, Fraction):
        res["value"] = {"t": "frac", "v": [ans.numerator, ans.denominator]}
    elif isinstance(ans, int):
        res["value"] = {"t": "int", "v": str(ans)}
    elif isinstance(ans, float):
        res["value"] = {"t": "float", "v": repr(ans)}
    elif isinstance(ans, Decimal):
        res["value"] = {"t": "dec", "v": str(ans)}
    elif ans is not None:
        try:
            if hasattr(ans, "p") and hasattr(ans, "q"):
                res["value"] = {"t": "frac", "v": [int(ans.p), int(ans.q)]}
            else:
                f = float(ans)
                res["value"] = {"t": "float", "v": repr(f)} if not f.is_integer() else {"t": "int", "v": str(int(f))}
        except Exception:
            res["value"] = {"t": "str", "v": str(ans)[:200]}
    res["ok"] = True
except BaseException as e:  # noqa
    res["error"] = f"{type(e).__name__}: {e}"[:300]
res["stdout"] = buf.getvalue()[-500:]
sys.__stdout__.write("\n@@RESULT@@" + json.dumps(res))
'''

_CODE_BLOCK = re.compile(r"```(?:python|py|Python)?\s*\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> Optional[str]:
    """Code from the model output: the first ```python``` block (or an unclosed one)."""
    if not text:
        return None
    blocks = _CODE_BLOCK.findall(text)
    if blocks:
        # prefer a block that assigns `answer`
        for b in blocks:
            if re.search(r"^\s*answer\s*=", b, re.M):
                return b
        return blocks[0]
    m = re.search(r"```(?:python|py)?\s*\n(.*)$", text, re.DOTALL)  # unclosed block
    if m:
        return m.group(1)
    if re.search(r"^\s*answer\s*=", text, re.M):
        return text
    return None


def _decode(value: dict):
    from decimal import Decimal
    t, v = value["t"], value["v"]
    if t == "frac":
        return Fraction(int(v[0]), int(v[1]))
    if t == "int":
        return int(v)
    if t == "float":
        return float(v)
    if t == "dec":
        return Decimal(v)
    return str(v)


def run_code(code: str, timeout: float = 5.0) -> dict:
    """Run one snippet. Returns {'ok': bool, 'value': python value or None, 'error': str}."""
    if not code or not code.strip():
        return {"ok": False, "value": None, "error": "no code"}
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _RUNNER], input=code, capture_output=True,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "value": None, "error": "timeout"}
    out = p.stdout
    if "@@RESULT@@" not in out:
        return {"ok": False, "value": None, "error": (p.stderr or "crash")[-300:]}
    res = json.loads(out.rsplit("@@RESULT@@", 1)[1])
    val = _decode(res["value"]) if res.get("value") else None
    if res.get("ok") and val is None:
        # no `answer` variable: fall back to the last printed line
        lines = [ln for ln in res.get("stdout", "").strip().splitlines() if ln.strip()]
        if lines:
            val = lines[-1]
    return {"ok": bool(res.get("ok")) and val is not None, "value": val,
            "error": res.get("error", "" if val is not None else "no answer variable")}


def run_many(codes: list, timeout: float = 5.0, workers: int = 8) -> list:
    """Run many snippets in parallel (identical snippets are executed once)."""
    uniq = {}
    for c in codes:
        if c and c not in uniq:
            uniq[c] = None
    keys = list(uniq)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k, r in zip(keys, ex.map(lambda c: run_code(c, timeout), keys)):
            uniq[k] = r
    return [uniq[c] if c else {"ok": False, "value": None, "error": "no code"} for c in codes]
