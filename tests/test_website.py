"""Static checks for the showcase site in website/ (no browser needed)."""
from __future__ import annotations

import colorsys
import json
import re
import shutil
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "website"
INDEX = SITE / "index.html"
CSS = SITE / "css" / "site.css"
FINAL = (ROOT / "docs" / "final_results.md").read_text(encoding="utf-8")
REPORT2 = (ROOT / "REPORT2.md").read_text(encoding="utf-8")
RECOVERY = (ROOT / "docs" / "recovery_eval.md").read_text(encoding="utf-8")

sys.path.insert(0, str(SITE / "tools"))
import stamp  # noqa: E402

# Face-free images allowed on the site, each derived from a checked file in docs/screenshots/.
ALLOWED_IMAGES = {
    "img/case.webp": "docs/screenshots/1_case_first_run.png",
    "img/demo-tab.webp": "docs/screenshots/2_demo_1280.png",
    "img/custody.webp": "docs/screenshots/3_custody_integrity.png",
}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg", ".avif", ".bmp", ".ico"}
CODE_EXT = {".html", ".css", ".js", ".svg", ".json"}
LOCAL_HOSTS = {"127.0.0.1", "localhost"}


def code_files():
    return [p for p in SITE.rglob("*") if p.is_file() and p.suffix.lower() in CODE_EXT]


def html() -> str:
    return INDEX.read_text(encoding="utf-8")


def css() -> str:
    return CSS.read_text(encoding="utf-8")


# ---------- network ----------

def test_no_external_urls():
    # Licence .txt files are not scanned: the OFL text itself names scripts.sil.org.
    bad = []
    for p in code_files():
        text = p.read_text(encoding="utf-8")
        for m in re.finditer(r"https?://([^/\s\"'<>)]+)", text):
            if m.group(1).split(":")[0] not in LOCAL_HOSTS:
                bad.append(f"{p.relative_to(SITE)}: {m.group(0)}")
        for m in re.finditer(r"""(?:src|href|url)\s*[=(]\s*["']?//""", text):
            bad.append(f"{p.relative_to(SITE)}: protocol-relative {m.group(0)}")
    assert not bad, bad


def test_no_cdn_or_remote_fonts_or_scripts():
    pattern = re.compile(r"googleapis|gstatic|jsdelivr|unpkg|cdnjs|cloudflare|fontawesome|typekit|"
                         r"googletagmanager|google-analytics|plausible.io|@import", re.I)
    hits = [f"{p.relative_to(SITE)}: {m.group(0)}" for p in code_files()
            for m in pattern.finditer(p.read_text(encoding="utf-8"))]
    assert not hits, hits
    for m in re.finditer(r"<script\b[^>]*>", html()):
        src = re.search(r'src="([^"]+)"', m.group(0))
        assert src, f"inline script not allowed: {m.group(0)}"
        assert (SITE / src.group(1)).is_file(), src.group(1)


def test_every_local_reference_exists():
    for r in re.findall(r'(?:src|href)="([^"#][^"]*)"', html()):
        assert not r.startswith(("http:", "https:", "//", "mailto:")), r
        assert (SITE / r).is_file(), r
    for r in re.findall(r'url\("([^"]+)"\)', css()):
        assert (CSS.parent / r).resolve().is_file(), r


def test_fonts_are_bundled_with_ofl_licences():
    urls = re.findall(r'url\("\.\./fonts/([^"]+)"\)', css())
    assert len(urls) >= 3
    for u in urls:
        assert (SITE / "fonts" / u).is_file(), u
    for fam in ("Archivo", "PublicSans", "IBMPlexMono"):
        text = (SITE / "fonts" / f"OFL-{fam}.txt").read_text(encoding="utf-8")
        assert "SIL Open Font License" in text and "Version 1.1" in text


# ---------- images ----------

def test_only_allowed_face_free_images():
    found = {p.relative_to(SITE).as_posix() for p in SITE.rglob("*") if p.suffix.lower() in IMAGE_EXT}
    assert found <= set(ALLOWED_IMAGES), found - set(ALLOWED_IMAGES)
    used = set(re.findall(r'<img[^>]+src="([^"]+)"', html()))
    assert used <= set(ALLOWED_IMAGES), used - set(ALLOWED_IMAGES)
    for src in ALLOWED_IMAGES.values():
        assert (ROOT / src).is_file(), src


def test_images_match_their_screenshot_and_are_small():
    from PIL import Image
    for site_path, src in ALLOWED_IMAGES.items():
        a, b = Image.open(SITE / site_path), Image.open(ROOT / src)
        assert abs(a.width / a.height - b.width / b.height) < 0.01, site_path
        assert (SITE / site_path).stat().st_size < 120_000, site_path
    for tag in re.findall(r"<img\b[^>]*>", html()):
        assert re.search(r'alt="[^"]{20,}"', tag), tag
        assert 'width="' in tag and 'height="' in tag, tag


def test_no_restricted_footage_named():
    for p in code_files():
        text = p.read_text(encoding="utf-8")
        for bad in ("_original.mp4", "extra_01", "me_walk_half"):
            assert bad not in text, f"{p.name}: {bad}"


def test_total_weight_is_small():
    total = sum(p.stat().st_size for p in SITE.rglob("*") if p.is_file() and "tools" not in p.parts)
    assert total < 700_000, total


# ---------- forbidden CSS ----------

def _root_vars(text: str) -> dict[str, str]:
    block = re.search(r":root\s*{([^}]*)}", text).group(1)
    return dict(re.findall(r"(--[\w-]+)\s*:\s*([^;]+);", block))


def _hsv(value: str, vars_: dict[str, str]):
    value = re.sub(r"var\((--[\w-]+)\)", lambda m: vars_.get(m.group(1), ""), value)
    for h in re.findall(r"#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b", value):
        h = "".join(c * 2 for c in h) if len(h) == 3 else h
        yield colorsys.rgb_to_hsv(*(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)))
    for r, g, b in re.findall(r"rgba?\(\s*(\d+)[,\s]+(\d+)[,\s]+(\d+)", value):
        yield colorsys.rgb_to_hsv(int(r) / 255, int(g) / 255, int(b) / 255)
    for _ in re.findall(r"\b(blue|purple|violet|indigo|navy|magenta|fuchsia|slateblue|royalblue)\b", value, re.I):
        yield (0.7, 1.0, 1.0)


def test_no_purple_or_blue_gradients():
    vars_ = _root_vars(css())
    for m in re.finditer(r"(?:repeating-)?(?:linear|radial|conic)-gradient\(([^;]*)", css() + html()):
        for h, s, _ in _hsv(m.group(1), vars_):
            assert not (s > 0.2 and 0.5 <= h <= 0.85), f"blue/purple gradient: {m.group(0)[:80]}"


def test_no_glass_or_glow():
    text = css() + html()
    assert "backdrop-filter" not in text
    assert "text-shadow" not in text
    assert "drop-shadow" not in text
    assert not re.search(r"filter\s*:[^;]*blur", text)
    for m in re.finditer(r"box-shadow\s*:\s*([^;]+);", text):
        for shadow in m.group(1).split(","):
            lengths = re.findall(r"(-?\d*\.?\d+)(?:px|rem|em)?(?=\s|$)", shadow.strip())
            # x y blur spread: only hard inset lines with zero blur are allowed, never a glow
            assert "inset" in shadow and (len(lengths) < 3 or float(lengths[2]) == 0), shadow


def test_no_bounce_or_overshoot_easing():
    text = css() + (SITE / "js" / "site.js").read_text(encoding="utf-8")
    assert not re.search(r"bounce|elastic|spring", text, re.I)
    for args in re.findall(r"cubic-bezier\(([^)]+)\)", text):
        y1, y2 = float(args.split(",")[1]), float(args.split(",")[3])
        assert 0 <= y1 <= 1 and 0 <= y2 <= 1, args


def test_reduced_motion_disables_motion():
    block = css().split("@media (prefers-reduced-motion: reduce)")[1]
    assert "transition: none" in block and "animation: none" in block
    assert "prefers-reduced-motion: reduce" in (SITE / "js" / "site.js").read_text(encoding="utf-8")


# ---------- content ----------

class _Text(HTMLParser):
    """Text of one element (by id): main text, and text under data-source="..." per source.
    Axis tick labels (data-axis) and stamps are skipped."""

    def __init__(self, target_id: str):
        super().__init__(convert_charrefs=True)
        self.target, self.stack = target_id, []
        self.main: list[str] = []
        self.sourced: dict[str, list[str]] = {}

    def handle_starttag(self, tag, attrs):
        if tag in stamp.VOID:
            return
        a = dict(attrs)
        if not self.stack:
            if a.get("id") == self.target:
                self.stack = [("main", tag)]
            return
        mode = self.stack[-1][0]
        if "data-axis" in a or "stamp" in (a.get("class") or "").split():
            mode = "skip"
        elif "data-source" in a:
            mode = "src:" + a["data-source"]
        self.stack.append((mode, tag))

    def handle_endtag(self, tag):
        if self.stack and tag not in stamp.VOID:
            while self.stack:
                _, t = self.stack.pop()
                if t == tag:
                    break

    def handle_data(self, data):
        if not self.stack:
            return
        mode = self.stack[-1][0]
        if mode == "main":
            self.main.append(data)
        elif mode.startswith("src:"):
            self.sourced.setdefault(mode[4:], []).append(data)


NUM = re.compile(r"[+\-−]?\d*\.\d+%?|\d+(?:\.\d+)?%")


def _numbers(text: str) -> set[str]:
    return {n.replace("−", "-") for n in NUM.findall(text)}


def _results():
    p = _Text("results")
    p.feed(html())
    return " ".join(p.main), {k: " ".join(v) for k, v in p.sourced.items()}


def test_every_results_number_is_in_final_results():
    main, _ = _results()
    nums = _numbers(main)
    assert len(nums) > 30
    missing = sorted(n for n in nums if n not in FINAL)
    assert not missing, missing


def test_recovery_numbers_are_in_report2():
    _, sourced = _results()
    assert set(sourced) == {"REPORT2.md"}
    nums = _numbers(sourced["REPORT2.md"])
    assert len(nums) > 10
    for n in nums:
        assert n in REPORT2 and n in RECOVERY, n


def test_key_results_are_stated_exactly():
    main, _ = _results()
    for fact in ("gain +0.004, 95% CI [-0.002, +0.014]", "medium 0.704 (n=15), severe 0.678 (n=15)",
                 "6.7%", "30 runs, 0 abstained", "seeds 42-46", "K=16"):
        assert fact in main, fact
    page = html()
    assert re.search(r'<th scope="row">F1</th>.*?<span class="v v-fail" data-tamper>FAIL</span>', page)
    for crit in ("F2", "F3", "R1", "C1"):
        row = re.search(rf'<th scope="row">{crit}</th>(.*?)</tr>', page).group(1)
        assert '<span class="v v-pass">PASS</span>' in row, crit
    assert '<span class="v v-tag">REPORT</span>' in re.search(r'<th scope="row">R2</th>(.*?)</tr>', page).group(1)


def test_charts_are_drawn_from_their_labels():
    page = html()
    bars = re.findall(r'<span class="bar" style="--v:([\d.]+)"></span></span><span class="bar-v">([\d.]+)</span>', page)
    assert len(bars) == 7
    for v, label in bars:
        assert v == label and label in FINAL

    def pos(x):  # axis -0.01 .. +0.04, percent of width
        return f"{round((x + 0.01) / 0.05 * 100, 6):g}%"

    assert f'class="ci-zero" style="left:{pos(0)}"' in page
    assert f'class="ci-need" style="left:{pos(0.03)}"' in page
    assert f'class="ci-bar" style="left:{pos(-0.002)};width:{round(0.016 / 0.05 * 100, 6):g}%"' in page
    assert f'class="ci-pt" style="left:{pos(0.004)}"' in page


def test_honest_claims():
    text = re.sub(r"<[^>]+>", " ", html())
    low = re.sub(r"\s+", " ", text.lower())
    assert "Not sufficient for identification without expert review." in text
    assert "INSUFFICIENT EVIDENCE" in text
    for m in re.finditer(r"reconstruct\w*", low):
        assert "does not reconstruct" in low[max(0, m.start() - 20):m.end()], low[m.start() - 40:m.end() + 20]
    assert "recovers video frames, not faces" in low
    assert not re.search(r"recover(s|ed|ing)? (the |a )?faces?\b", low)
    for word in ("lorem", "ipsum", "testimonial", "trusted by", "john doe", "jane doe"):
        assert word not in low, word
    for need in ("simulated damage only", "no real dvr formats tested", "three held-out subjects",
                 "non-commercial"):
        assert need in low, need


def test_page_structure_and_accessibility_basics():
    page = html()
    assert '<html lang="en">' in page
    assert 'class="skip" href="#main"' in page and 'id="main"' in page
    assert page.count("<h1") == 1
    levels = [int(h) for h in re.findall(r"<h([1-6])\b", page)]
    for a, b in zip(levels, levels[1:]):
        assert b <= a + 1, levels
    assert 'name="viewport" content="width=device-width, initial-scale=1"' in page
    assert "user-scalable" not in page and "maximum-scale" not in page
    assert ":focus-visible" in css()
    assert "outline: none" not in css().replace("main:focus { outline: none; }", "")
    ids = re.findall(r'\sid="([^"]+)"', page)
    assert len(ids) == len(set(ids))
    for ref in re.findall(r'aria-(?:labelledby|describedby)="([^"]+)"', page):
        for i in ref.split():
            assert i in ids, i


# ---------- custody stamps ----------

def test_stamps_are_current():
    page = html()
    assert stamp.stamped(page) == page, "run: venv\\Scripts\\python website\\tools\\stamp.py"
    texts = stamp.section_texts(page)
    assert len(texts) == 8 and all(len(t) > 300 for t in texts)


def test_stamps_detect_a_flipped_verdict():
    page = html()
    tampered = page.replace("data-tamper>FAIL<", "data-tamper>PASS<")
    assert tampered != page
    a, b = stamp.chain(stamp.section_texts(page)), stamp.chain(stamp.section_texts(tampered))
    assert a[:4] == b[:4] and all(x != y for x, y in zip(a[4:], b[4:]))


NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_js_sha256_matches_python():
    import hashlib
    samples = ["", "abc", "link 4 · results – ≥ +0.03", "x" * 1000]
    js = ("const s=require(process.argv[1]);const a=JSON.parse(process.argv[2]);"
          "console.log(JSON.stringify(a.map(s)))")
    out = subprocess.run([NODE, "-e", js, str(SITE / "js" / "sha256.js"), json.dumps(samples)],
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout
    assert json.loads(out) == [hashlib.sha256(s.encode("utf-8")).hexdigest() for s in samples]


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_toy_demo_abstains_on_destroyed_and_passes_on_light():
    js = ("const T=require(process.argv[1]);const o={};for(const p of ['light','medium','severe','destroyed'])"
          "{o[p]=[];for(let s=40;s<=49;s++)o[p].push(T.run(p,s).abstain)}console.log(JSON.stringify(o))")
    out = json.loads(subprocess.run([NODE, "-e", js, str(SITE / "js" / "demo-core.js")],
                                    capture_output=True, text=True, check=True).stdout)
    assert not any(out["light"]) and not any(out["medium"])
    assert all(out["destroyed"])
    assert 0 < sum(out["severe"]) < 10
