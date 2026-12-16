"""Regenerates field-guide.html (offline advice page) from kb/diseases.json so the two can never drift apart.
    python scripts/build_field_guide.py
"""
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STYLE = ("body{font:18px/1.5 system-ui;max-width:48rem;margin:auto;padding:2rem;color:#203d30}"
         "details{padding:.8rem;border-bottom:1px solid #adb}summary{cursor:pointer;font-weight:600}"
         "h3{margin:.8rem 0 .2rem;font-size:1rem}ul{margin:.2rem 0}.note{color:#5b6b62;font-size:.9rem}")


def li(items):
    return "<ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in items) + "</ul>"


def main():
    kb = json.loads((ROOT / "kb" / "diseases.json").read_text(encoding="utf-8"))
    parts = []
    for e in kb.values():
        src = "".join(f'<li><a href="{html.escape(s)}">{html.escape(s)}</a></li>' for s in e["sources"])
        parts.append(f"<details><summary>{html.escape(e['crop'])} — {html.escape(e['disease'])}</summary>"
                     f"<h3>Symptoms</h3>{li(e['symptoms'])}<h3>Cause</h3><p>{html.escape(e['cause'])}</p>"
                     f"<h3>Prevention</h3>{li(e['prevention'])}<h3>Recommended practices</h3>{li(e['practices'])}"
                     f"<h3>Sources</h3><ul>{src}</ul></details>")
    page = ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            f"<title>Crop field guide</title><style>{STYLE}</style></head><body><h1>Crop field guide</h1>"
            "<p>Select a crop condition to read its signs and care guidance. This offline reference is generated from kb/diseases.json.</p>"
            + "".join(parts) +
            "<p class=\"note\">Guidance only, paraphrased from the cited extension pages. For serious outbreaks or any chemical treatment, "
            "consult a local agricultural expert.</p></body></html>\n")
    (ROOT / "field-guide.html").write_text(page, encoding="utf-8")
    print("wrote field-guide.html")


if __name__ == "__main__":
    main()
