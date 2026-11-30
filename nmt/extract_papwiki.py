"""Extract plain-text articles from the Papiamento Wikipedia dump.

Input:  data/raw/papwiki/papwiki-latest-pages-articles.xml.bz2 (https://dumps.wikimedia.org/papwiki/latest/)
Output: data/raw/papwiki/articles.jsonl, one line per article: {id, title, url, revision_timestamp, text}
        (main namespace, no redirects; wikitext stripped with mwparserfromhell, one paragraph per line).
Licence: CC BY-SA 4.0; attribution = the article URL (its history lists the authors).
clean_mono.py reads articles.jsonl as source "papwiki" and splits it by orthography (pap.wikipedia mixes
Curaçao and Aruban spelling).
"""
import bz2
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote

import mwparserfromhell

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data/raw/papwiki"
SKIP_LINE = re.compile(r"^(\s*[|!{}]|\s*(Category|Kategoria|Categoria|File|Image|Archivo|Imagen|Mapa)\s*:|thumb\||\s*\*?\s*$)", re.I)


def plain(wikitext):
    code = mwparserfromhell.parse(wikitext)
    for t in code.filter_templates(recursive=False):
        try:
            code.remove(t)
        except ValueError:
            pass
    for tag in code.filter_tags(recursive=True):
        if str(tag.tag).lower() in ("ref", "gallery", "table", "math", "timeline"):
            try:
                code.remove(tag)
            except ValueError:
                pass
    text = code.strip_code(normalize=True, collapse=True)
    lines = []
    for line in text.split("\n"):
        line = re.sub(r"\s+", " ", line).strip()
        if not line or SKIP_LINE.match(line) or re.fullmatch(r"=+.*=+", line):
            continue
        lines.append(line.lstrip("*#:; ").strip())
    return "\n".join(l for l in lines if l)


def main():
    src = D / "papwiki-latest-pages-articles.xml.bz2"
    n = 0
    with bz2.open(src, "rb") as f, (D / "articles.jsonl").open("w", encoding="utf-8") as out:
        ns = ""
        for event, el in ET.iterparse(f, events=("end",)):
            tag = el.tag.rsplit("}", 1)[-1]
            if not ns and "}" in el.tag:
                ns = el.tag.split("}")[0] + "}"
            if tag != "page":
                continue
            if el.findtext(f"{ns}ns") == "0" and el.find(f"{ns}redirect") is None:
                title = el.findtext(f"{ns}title")
                rev = el.find(f"{ns}revision")
                text = plain(rev.findtext(f"{ns}text") or "")
                if len(text.split()) >= 20:
                    out.write(json.dumps({
                        "id": int(el.findtext(f"{ns}id")), "title": title,
                        "url": "https://pap.wikipedia.org/wiki/" + quote(title.replace(" ", "_")),
                        "revision_timestamp": rev.findtext(f"{ns}timestamp"), "text": text,
                    }, ensure_ascii=False) + "\n")
                    n += 1
            el.clear()
    print(f"{n} articles -> {D / 'articles.jsonl'}")


if __name__ == "__main__":
    main()
