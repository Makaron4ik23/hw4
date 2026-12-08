"""Prompting strategies. Each strategy turns a problem into chat messages and says
how the model output is read: 'text' (a 'Відповідь: <число>' line) or 'code'
(a python block that we execute)."""
from __future__ import annotations

from .data import parse_json_list

DIRECT = (
    "Розв'яжи задачу з математики для 5 класу. У відповіді напиши лише одне число — "
    "без пояснень і без одиниць виміру. Десятковий дріб пиши через крапку, звичайний дріб — у вигляді a/b.\n\n"
    "Задача: {q}"
)

COT = (
    "Розв'яжи задачу з математики для 5 класу. Міркуй крок за кроком і перевіряй кожне обчислення. "
    "В останньому рядку напиши «Відповідь: <число>» — лише число, без одиниць виміру. "
    "Десятковий дріб пиши через крапку, звичайний дріб — у вигляді a/b.\n\n"
    "Задача: {q}"
)

FEWSHOT_STEPS = (
    "Розв'яжи задачу з математики для 5 класу. Спочатку запиши проміжні результати обчислень "
    "(якщо вони потрібні), а потім рядок «Відповідь: <число>» — лише число, без одиниць виміру. "
    "Десятковий дріб пиши через крапку, звичайний дріб — у вигляді a/b.\n\n"
    "Задача: {q}"
)

POT = (
    "Розв'яжи математичну задачу для 5 класу, написавши коротку програму на Python.\n"
    "Правила:\n"
    "- Уважно прочитай умову: що саме треба знайти і в яких одиницях.\n"
    "- Перед кожним кроком обчислень напиши короткий коментар українською (# ...).\n"
    "- Остаточну відповідь (одне число) збережи у змінну answer.\n"
    "- Для звичайних дробів використовуй Fraction (вже імпортовано), десяткові дроби пиши через крапку (3.5).\n"
    "- Нічого не округлюй, якщо в умові прямо не сказано «округли». Лише тоді: round(x, -1) — до десятків, "
    "round(x, -2) — до сотень, round(x, -3) — до тисяч (половина округлюється вгору).\n"
    "- Не використовуй input() і нічого не друкуй.\n"
    "Відповідай лише блоком коду ```python ... ```.\n\n"
    "Задача: {q}"
)

STRATEGIES = {
    # name: (template, parse mode, uses few-shot examples)
    "direct": (DIRECT, "text", None),
    "cot": (COT, "text", None),
    "fewshot_steps": (FEWSHOT_STEPS, "text", "steps"),
    "pot": (POT, "code", None),
    "fewshot_pot": (POT, "code", "teacher_code"),
}


def _steps_answer(ex: dict) -> str:
    steps = parse_json_list(ex.get("steps", ""))
    out = ""
    if steps:
        out = "Проміжні результати: " + "; ".join(str(s) for s in steps) + "\n"
    return out + f"Відповідь: {ex['answer']}"


def code_block(code: str) -> str:
    return "```python\n" + code.strip("\n") + "\n```"


def build_messages(strategy: str, statement: str, examples: list | None = None) -> list:
    """Chat messages for one problem. Few-shot examples become previous chat turns."""
    tmpl, _, shots = STRATEGIES[strategy]
    msgs = []
    if shots and examples:
        for ex in examples:
            msgs.append({"role": "user", "content": tmpl.format(q=ex["statement"])})
            if shots == "steps":
                msgs.append({"role": "assistant", "content": _steps_answer(ex)})
            else:
                msgs.append({"role": "assistant", "content": code_block(ex["code"])})
    msgs.append({"role": "user", "content": tmpl.format(q=statement)})
    return msgs


def parse_mode(strategy: str) -> str:
    return STRATEGIES[strategy][1]


def spurious_round(code: str, statement: str) -> bool:
    """Program rounds although the problem does not ask for rounding (bad teacher habit, see notebook 01)."""
    return "round(" in code and "кругл" not in statement.lower()
