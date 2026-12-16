"""Knowledge base access + validation (Anas). Advice is a LOOKUP from kb/diseases.json, never generated at run time.

    kb = load_kb()                         # kb/diseases.json, or kb/diseases.template.json if the real file is not written yet
    entry = lookup(kb, "Tomato___Early_blight")
    problems = validate_kb(kb)             # structure only: all 13 classes present, right types
    problems = validate_kb(kb, strict=True)   # ALSO: no TODO text, no empty lists, every entry has >= 1 source  (must be [] at the end)

Schema per class name (the same `Crop___Condition` folder names used everywhere):
    {"crop": str, "disease": str, "symptoms": [str], "cause": str, "prevention": [str], "practices": [str], "sources": [str]}
"""
from __future__ import annotations

import json
from pathlib import Path

from src import config

KB_PATH = config.ROOT / "kb" / "diseases.json"
TEMPLATE_PATH = config.ROOT / "kb" / "diseases.template.json"
LIST_FIELDS = ("symptoms", "prevention", "practices", "sources")
STR_FIELDS = ("crop", "disease", "cause")


def load_kb(path: Path | None = None) -> dict:
    p = Path(path) if path else (KB_PATH if KB_PATH.exists() else TEMPLATE_PATH)
    return json.loads(p.read_text(encoding="utf-8"))


def is_template(kb: dict) -> bool:
    return any("TODO" in json.dumps(v) for v in kb.values())


def main() -> int:
    """python -m src.kb [--strict] [path]  -> prints problems, exit code 1 if any."""
    import sys
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    kb = load_kb(Path(args[0]) if args else None)
    problems = validate_kb(kb, strict="--strict" in sys.argv)
    print("\n".join(problems) if problems else f"OK: {len(kb)} entries" + (" (still the TEMPLATE)" if is_template(kb) else ""))
    return 1 if problems else 0


def lookup(kb: dict, class_name: str) -> dict | None:
    return kb.get(class_name)


def validate_kb(kb: dict, strict: bool = False, classes: list[str] | None = None) -> list[str]:
    problems: list[str] = []
    for cls in classes or config.CLASSES:
        e = kb.get(cls)
        if e is None:
            problems.append(f"{cls}: missing entry")
            continue
        for f in STR_FIELDS:
            if not isinstance(e.get(f), str) or not e[f].strip():
                problems.append(f"{cls}: '{f}' must be a non-empty string")
        for f in LIST_FIELDS:
            v = e.get(f)
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                problems.append(f"{cls}: '{f}' must be a list of strings")
            elif strict and not v:
                problems.append(f"{cls}: '{f}' is empty")
        if strict and "TODO" in json.dumps(e):
            problems.append(f"{cls}: still contains TODO text")
    for extra in set(kb) - set(classes or config.CLASSES):
        problems.append(f"{extra}: not a known class name")
    return problems


if __name__ == "__main__":
    raise SystemExit(main())

