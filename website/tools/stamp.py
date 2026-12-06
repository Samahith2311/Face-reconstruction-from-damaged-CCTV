"""Write the custody stamps into website/index.html.

Each <section data-link="N"> is one link. Its text is the section's text content without
elements of class "stamp" and without elements carrying data-unhashed, with every run of
whitespace collapsed to one space. hash_N = sha256(hash_(N-1) + "\\n" + text_N), hash_-1 = 64 zeros.
site.js computes the same thing in the browser, and tests/test_website.py checks the stamps.

Usage: venv\\Scripts\\python website\\tools\\stamp.py         (rewrite stamps)
       venv\\Scripts\\python website\\tools\\stamp.py --check (exit 1 if a stamp is stale)
"""
from __future__ import annotations

import hashlib
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

INDEX = Path(__file__).resolve().parents[1] / "index.html"
GENESIS = "0" * 64
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}


class _Sections(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.texts: dict[int, list[str]] = {}
        self._stack: list[tuple[str, bool]] = []  # (tag, excluded)
        self._link: int | None = None
        self._link_depth = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in VOID:
            return
        excluded = bool(self._stack and self._stack[-1][1])
        if self._link is not None and (
            "stamp" in (a.get("class") or "").split() or "data-unhashed" in a or tag in ("script", "style")
        ):
            excluded = True
        if tag == "section" and "data-link" in a:
            self._link = int(a["data-link"])
            self._link_depth = len(self._stack)
            self.texts[self._link] = []
        self._stack.append((tag, excluded))

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        while self._stack:
            t, _ = self._stack.pop()
            if t == tag:
                break
        if tag == "section" and self._link is not None and len(self._stack) == self._link_depth:
            self._link = None

    def handle_data(self, data):
        if self._link is not None and not (self._stack and self._stack[-1][1]):
            self.texts[self._link].append(data)


def section_texts(html: str) -> list[str]:
    p = _Sections()
    p.feed(html)
    return [re.sub(r"\s+", " ", "".join(p.texts[k])).strip() for k in sorted(p.texts)]


def chain(texts: list[str]) -> list[str]:
    out, prev = [], GENESIS
    for t in texts:
        prev = hashlib.sha256((prev + "\n" + t).encode("utf-8")).hexdigest()
        out.append(prev)
    return out


def stamped(html: str) -> str:
    hashes = chain(section_texts(html))
    prevs = [GENESIS] + hashes[:-1]
    for i, (h, p) in enumerate(zip(hashes, prevs)):
        html = re.sub(rf'(<code data-hash="{i}">)[^<]*(</code>)', rf"\g<1>{h}\g<2>", html)
        html = re.sub(rf'(<code data-prev="{i}">)[^<]*(</code>)', rf"\g<1>{p}\g<2>", html)
    return re.sub(r'(<code id="chain-head">)[^<]*(</code>)', rf"\g<1>{hashes[-1]}\g<2>", html)


def main(argv: list[str]) -> int:
    html = INDEX.read_text(encoding="utf-8")
    new = stamped(html)
    if "--check" in argv:
        if new != html:
            print("stale stamps: run website/tools/stamp.py")
            return 1
        print("stamps current")
        return 0
    INDEX.write_text(new, encoding="utf-8", newline="\n")
    print("head", chain(section_texts(new))[-1])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
