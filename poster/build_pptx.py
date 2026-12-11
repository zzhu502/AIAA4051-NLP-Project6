#!/usr/bin/env python3
"""Build a natively editable 56cm x 86cm PowerPoint poster (poster/poster.pptx)
strictly aligned with poster/poster.pdf under Scheme A (100% native prose/tables):

Anti-misalignment engineering guarantees:
1. Exact point line spacing (<a:spcPts>) instead of relative <a:spcPct>, eliminating
   PowerPoint/WPS 1.15-1.18x Times New Roman native-leading amplification.
2. AFM font-metric word-wrap & height prediction (Adobe Times Roman + Helvetica)
   with conservative cross-platform width safety (+5% prose / +10% table cells)
   and two-pass LaTeX-style \\vfill column balancing (zero hardcoded box heights).
3. Complete OOXML font declarations (<a:latin>, <a:ea>, <a:cs>) + native subscript
   baseline="-25000" to prevent CJK/symbol font fallback on Chinese Win/Mac/WPS.
4. Native Table 1 bound explicitly to PowerPoint's blank style GUID (No Style, No
   Grid) with full <a:tcPr> on merged continuation cells and wrap-proof row heights.
5. 350-DPI transparent-background figures & equations via pdftocairo rendered at
   1:1 natural LaTeX physical scale (never upscaled past natural size).
6. Hard build-time assertions for canvas bounds, zero pairwise box overlap, zero
   worst-case text overflow, and zero unintended table cell wrapping.
"""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from xml.sax.saxutils import escape

CM_TO_EMU = 360000
PT_TO_100 = 100
PT_TO_CM = 2.54 / 72.0
SLIDE_W_CM = 56.0
SLIDE_H_CM = 86.0
MARGIN_X_CM = 2.1
MARGIN_TOP_CM = 1.50
MARGIN_BOT_CM = 1.50
CONTENT_W_CM = SLIDE_W_CM - 2 * MARGIN_X_CM  # 51.8 cm
GUTTER_CM = 2.0
COL_W_CM = (CONTENT_W_CM - GUTTER_CM) / 2.0  # 24.9 cm
LEFT_X_CM = MARGIN_X_CM                      # 2.1 cm
RIGHT_X_CM = MARGIN_X_CM + COL_W_CM + GUTTER_CM  # 29.0 cm

FONT_PROSE = "Times New Roman"
FONT_TABLE = "Arial"

# PowerPoint built-in "No Style, No Grid" table style GUID
NO_STYLE_TABLE_GUID = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"

# Conservative cross-platform font-width safety multiplier (Win/Mac PowerPoint + WPS)
PROSE_WIDTH_SAFETY = 1.08
TABLE_WIDTH_SAFETY = 1.12

# Unified 3-Color System + Neutrals (matching poster.tex)
C_NAVY = "1B3B6F"
C_TEAL = "0E7C7B"
C_TEAL_DARK = "0B6362"
C_TEAL_ROW = "EDF7F7"
C_TEAL_BORDER = "87C3C2"
C_NAVY_BORDER = "99ACC7"
C_CRIMSON = "B91C1C"
C_CRIMSON_BG = "FDF3F3"
C_CRIMSON_BORDER = "E5A9A9"
C_AMBER = "C27803"
C_SLATE = "475569"
C_INK = "1E293B"
C_SOFTBG = "F4F7FA"
C_RULE = "CBD5E1"
C_GRAY = "808080"
C_WHITE = "FFFFFF"
C_BLACK = "000000"


def mix_hex(hex1: str, pct: float, hex2: str = "FFFFFF") -> str:
    """Exact LaTeX xcolor `hex1!pct!hex2` linear sRGB mix."""
    t = max(0.0, min(100.0, float(pct))) / 100.0
    r1, g1, b1 = int(hex1[0:2], 16), int(hex1[2:4], 16), int(hex1[4:6], 16)
    r2, g2, b2 = int(hex2[0:2], 16), int(hex2[2:4], 16), int(hex2[4:6], 16)
    r = int(round(r1 * t + r2 * (1.0 - t)))
    g = int(round(g1 * t + g2 * (1.0 - t)))
    b = int(round(b1 * t + b2 * (1.0 - t)))
    return f"{r:02X}{g:02X}{b:02X}"


def round_adj(w_cm: float, h_cm: float, radius_pt: float) -> int:
    """Convert TikZ physical `rounded corners=<radius_pt>pt` into OOXML roundRect `adj`."""
    r_cm = pt_to_cm(radius_pt)
    denom = max(min(w_cm, h_cm), 0.01)
    return max(0, min(50000, int(round((r_cm / denom) * 100000.0))))


def cm(val: float) -> int:
    return int(round(val * CM_TO_EMU))


def pt_to_cm(val_pt: float) -> float:
    return val_pt * PT_TO_CM


def png_dimensions(path: Path) -> tuple[int, int]:
    with open(path, "rb") as f:
        header = f.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a valid PNG: {path}")
    w, h = struct.unpack(">II", header[16:24])
    return w, h


# ============================================================================
# AFM Font Metric Loader & Cross-Platform PowerPoint Word-Wrap Predictor
# ============================================================================

_AFM_NAME_TO_CHAR = {
    "space": " ", "exclam": "!", "quotedbl": '"', "numbersign": "#", "dollar": "$",
    "percent": "%", "ampersand": "&", "quotesingle": "'", "parenleft": "(", "parenright": ")",
    "asterisk": "*", "plus": "+", "comma": ",", "hyphen": "-", "period": ".", "slash": "/",
    "colon": ":", "semicolon": ";", "less": "<", "equal": "=", "greater": ">", "question": "?",
    "at": "@", "bracketleft": "[", "backslash": "\\", "bracketright": "]", "asciicircum": "^",
    "underscore": "_", "grave": "`", "braceleft": "{", "bar": "|", "braceright": "}",
    "asciitilde": "~", "endash": "–", "emdash": "—", "multiply": "×", "minus": "−",
    "periodcentered": "·", "quoteleft": "‘", "quoteright": "’", "quotedblleft": "“",
    "quotedblright": "”", "bullet": "•", "ellipsis": "…",
}

_AFM_DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]

# Conservative fallback widths (per 1000 em) for Unicode glyphs absent from standard AFM
_UNICODE_FALLBACK_W1000 = {
    "≤": 560, "≥": 560, "→": 1000, "⇒": 950, "⊆": 780, "π": 550, "ū": 520,
    "·": 280, "×": 584, "−": 584, "–": 556, "—": 1000, "…": 1000,
    "✓": 780, "∞": 780, "λ": 560, "′": 280,
    "~": 541, "’": 333, "‘": 333, "“": 444, "”": 444,
}


def _load_single_afm(path: Path) -> dict[str, int]:
    widths: dict[str, int] = {}
    if not path.exists():
        return widths
    for line in path.read_text(encoding="latin-1").splitlines():
        if not line.startswith("C "):
            continue
        w = None
        name = None
        for part in line.split(";"):
            p = part.strip()
            if p.startswith("WX "):
                w = int(p.split()[1])
            elif p.startswith("N "):
                name = p.split()[1]
        if w is not None and name is not None:
            if len(name) == 1:
                widths[name] = w
            elif name in _AFM_NAME_TO_CHAR:
                widths[_AFM_NAME_TO_CHAR[name]] = w
            elif name in _AFM_DIGITS:
                widths[str(_AFM_DIGITS.index(name))] = w
    return widths


class FontMetrics:
    """Adobe Times Roman & Helvetica AFM metrics (1:1 metric-compatible with
    Times New Roman & Arial)."""

    def __init__(self) -> None:
        base = Path("/usr/share/texlive/texmf-dist/fonts/afm/adobe")
        mapping = {
            (FONT_PROSE, False, False): base / "times/ptmr8a.afm",
            (FONT_PROSE, True, False):  base / "times/ptmb8a.afm",
            (FONT_PROSE, False, True):  base / "times/ptmri8a.afm",
            (FONT_PROSE, True, True):   base / "times/ptmbi8a.afm",
            (FONT_TABLE, False, False): base / "helvetic/phvr8a.afm",
            (FONT_TABLE, True, False):  base / "helvetic/phvb8a.afm",
            (FONT_TABLE, False, True):  base / "helvetic/phvro8a.afm",
            (FONT_TABLE, True, True):   base / "helvetic/phvbo8a.afm",
        }
        self.tables: dict[tuple[str, bool, bool], dict[str, int]] = {}
        loaded = 0
        for key, path in mapping.items():
            tbl = _load_single_afm(path)
            if tbl:
                loaded += 1
            self.tables[key] = tbl
        self.afm_loaded = loaded == len(mapping)

    def char_width_cm(
        self,
        ch: str,
        font: str,
        bold: bool,
        italic: bool,
        size_pt: float,
        baseline_pct: int = 0,
    ) -> float:
        tbl = self.tables.get((font, bold, italic)) or self.tables.get((FONT_PROSE, False, False)) or {}
        if ch in tbl:
            w1000 = tbl[ch]
        elif ch in _UNICODE_FALLBACK_W1000:
            w1000 = _UNICODE_FALLBACK_W1000[ch]
        else:
            # Conservative fallback if AFM file is absent on another host
            w1000 = 280 if ch == " " else (660 if ch.isupper() else 520)
        # PowerPoint automatically scales subscript/superscript (baseline != 0) to ~58-65% size
        scale = 0.65 if baseline_pct != 0 else 1.0
        return (w1000 / 1000.0) * (size_pt * scale) * PT_TO_CM

    def text_width_cm(
        self,
        text: str,
        font: str,
        bold: bool,
        italic: bool,
        size_pt: float,
        baseline_pct: int = 0,
    ) -> float:
        return sum(self.char_width_cm(c, font, bold, italic, size_pt, baseline_pct) for c in text)


METRICS = FontMetrics()


# ============================================================================
# Standalone LaTeX -> 350-DPI Transparent PNG Compiler (1:1 Physical Scale)
# ============================================================================

STANDALONE_FIG_PREAMBLE = r"""\documentclass[border=2pt]{standalone}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{fix-cm}
\usepackage{anyfontsize}
\usepackage{mathptmx}
\usepackage[scaled=0.92]{helvet}
\usepackage{amsmath,amssymb,mathtools}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,backgrounds,fit,patterns,positioning,shapes.geometric}
\usepackage{pgfplots}
\usetikzlibrary{pgfplots.groupplots}
\pgfplotsset{compat=1.18}
\definecolor{navycol}{HTML}{1B3B6F}
\definecolor{tealcol}{HTML}{0E7C7B}
\definecolor{crimsoncol}{HTML}{B91C1C}
\definecolor{ambercol}{HTML}{C27803}
\definecolor{slatecol}{HTML}{475569}
\definecolor{inkcol}{HTML}{1E293B}
\definecolor{softbg}{HTML}{F4F7FA}
\definecolor{rulegray}{HTML}{CBD5E1}
\color{inkcol}
\begin{document}
"""


@dataclass
class CompiledGraphic:
    png_path: Path
    px_w: int
    px_h: int
    natural_w_cm: float
    natural_h_cm: float


def compile_standalone_graphic(
    tex_body: str,
    out_png: Path,
    work_dir: Path,
    stem: str,
    dpi: int = 350,
    transparent: bool = True,
) -> CompiledGraphic:
    tex_path = work_dir / f"{stem}.tex"
    tex_path.write_text(STANDALONE_FIG_PREAMBLE + tex_body + "\n\\end{document}\n", encoding="utf-8")
    proc = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
        cwd=work_dir,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pdflatex failed for {stem}:\n{proc.stdout[-1500:]}\n{proc.stderr}")
    pdf_path = work_dir / f"{stem}.pdf"

    # Read exact natural physical page size in cm from pdfinfo
    info = subprocess.run(["pdfinfo", str(pdf_path)], check=True, capture_output=True, text=True).stdout
    nat_w_cm = nat_h_cm = None
    for ln in info.splitlines():
        if "Page size:" in ln:
            parts = ln.split(":")[1].strip().split()
            nat_w_cm = float(parts[0]) * PT_TO_CM
            nat_h_cm = float(parts[2]) * PT_TO_CM
            break
    if nat_w_cm is None or nat_h_cm is None:
        raise RuntimeError(f"Could not read Page size for {pdf_path}")

    out_prefix = work_dir / f"{stem}_out"
    if transparent and shutil.which("pdftocairo"):
        subprocess.run(
            ["pdftocairo", "-png", "-transp", "-r", str(dpi), "-singlefile", str(pdf_path), str(out_prefix)],
            check=True,
            capture_output=True,
        )
    else:
        subprocess.run(
            ["pdftoppm", "-png", "-r", str(dpi), "-singlefile", str(pdf_path), str(out_prefix)],
            check=True,
            capture_output=True,
        )
    rendered = work_dir / f"{stem}_out.png"
    shutil.copy2(rendered, out_png)
    px_w, px_h = png_dimensions(out_png)
    return CompiledGraphic(out_png, px_w, px_h, nat_w_cm, nat_h_cm)


# ============================================================================
# Rich Paragraph & Run Model (Exact spcPts + Native Sub/Superscripts)
# ============================================================================

@dataclass
class Run:
    text: str
    size: float = 20.0
    bold: bool = False
    italic: bool = False
    color: str = C_INK
    font: str = FONT_PROSE
    baseline: int = 0  # -25000 for subscript, +30000 for superscript


@dataclass
class Para:
    runs: list[Run]
    align: str = "l"  # l, ctr, r, just
    space_before_pt: float = 0.0
    space_after_pt: float = 0.0
    line_pt: float = 25.2  # Exact baseline-to-baseline leading in pt (<a:spcPts>)
    bullet: bool = False
    bullet_color: str = C_TEAL


def bullet_mar_l_cm(bullet: bool) -> float:
    return 0.64 if bullet else 0.0  # 230400 EMU (~1.10em @ 20pt matching poster.tex)


def estimate_para_lines(p: Para, box_w_cm: float, pad_lr_cm: float, width_safety: float = PROSE_WIDTH_SAFETY) -> int:
    """Predict wrapped line count in PowerPoint/WPS under conservative width safety."""
    avail_w = box_w_cm - 2.0 * pad_lr_cm - bullet_mar_l_cm(p.bullet)
    if avail_w <= 0.1:
        raise ValueError(f"Available text width too small: {avail_w:.2f} cm")

    # Tokenize across runs, merging adjacent non-space runs (e.g. bold/italic/sub within a word)
    tokens: list[tuple[str, str, float]] = []
    for r in p.runs:
        i = 0
        txt = r.text
        while i < len(txt):
            if txt[i] == " ":
                j = i
                while j < len(txt) and txt[j] == " ":
                    j += 1
                seg = txt[i:j]
                w = METRICS.text_width_cm(seg, r.font, r.bold, r.italic, r.size, r.baseline) * width_safety
                tokens.append((" ", seg, w))
                i = j
            else:
                j = i
                while j < len(txt) and txt[j] != " ":
                    j += 1
                seg = txt[i:j]
                w = METRICS.text_width_cm(seg, r.font, r.bold, r.italic, r.size, r.baseline) * width_safety
                if tokens and tokens[-1][0] == "W":
                    tokens[-1] = ("W", tokens[-1][1] + seg, tokens[-1][2] + w)
                else:
                    tokens.append(("W", seg, w))
                i = j

    lines = 1
    cur_w = 0.0
    for kind, _seg, sw in tokens:
        if kind == " ":
            if cur_w > 0.0:
                cur_w += sw
        else:
            if cur_w > 0.0 and cur_w + sw > avail_w:
                lines += 1
                cur_w = sw
            else:
                cur_w += sw
    return lines


def measure_textbox_height(
    paras: list[Para],
    box_w_cm: float,
    pad_lr_cm: float = 0.06,
    pad_tb_cm: float = 0.06,
    width_safety: float = PROSE_WIDTH_SAFETY,
    extra_cushion_cm: float = 0.16,
) -> tuple[float, list[int]]:
    """Measure required box height (cm) under exact spcPts leading + cushion."""
    total_cm = 2.0 * pad_tb_cm + extra_cushion_cm
    line_counts: list[int] = []
    for p in paras:
        n_lines = estimate_para_lines(p, box_w_cm, pad_lr_cm, width_safety=width_safety)
        line_counts.append(n_lines)
        max_sz = max((r.size for r in p.runs), default=12.0)
        # First line in PowerPoint can occupy max(1.18 * font_size, line_pt)
        effective_line_pt = max(p.line_pt, max_sz * 1.15)
        first_line_pt = max(p.line_pt, max_sz * 1.18)
        para_pt = p.space_before_pt + first_line_pt + max(0, n_lines - 1) * effective_line_pt + p.space_after_pt
        total_cm += pt_to_cm(para_pt)
    return total_cm, line_counts


def fit_graphic_size(g: CompiledGraphic, max_w: float, max_h: float, allow_upscale: bool = False) -> tuple[float, float]:
    """Preserve exact 1:1 LaTeX physical size unless clamping to max_w/max_h is needed."""
    w = g.natural_w_cm
    h = g.natural_h_cm
    if allow_upscale:
        scale = min(max_w / w, max_h / h)
    else:
        scale = min(1.0, max_w / w, max_h / h)
    return w * scale, h * scale


# ============================================================================
# Native OOXML Slide Builder with Built-In Overlap & Overflow Auditing
# ============================================================================

@dataclass
class BoxRecord:
    name: str
    x: float
    y: float
    w: float
    h: float
    group: str = "top"  # Only non-nested elements in same/overlapping space checked


@dataclass
class TextAuditRecord:
    name: str
    box_h: float
    nominal_h: float
    worst_h: float
    nominal_lines: list[int]
    worst_lines: list[int]


class SlideBuilder:
    def __init__(self) -> None:
        self._id = 2
        self.elements: list[str] = []
        self.images: list[tuple[str, Path, str]] = []
        self.image_cache: dict[Path, str] = {}
        self.boxes: list[BoxRecord] = []
        self.text_audits: list[TextAuditRecord] = []
        self.table_warnings: list[str] = []

    def next_id(self) -> int:
        val = self._id
        self._id += 1
        return val

    def _run_xml(self, r: Run) -> str:
        attrs = ['lang="en-US"', f'sz="{int(round(r.size * PT_TO_100))}"', 'dirty="0"']
        if r.bold:
            attrs.append('b="1"')
        if r.italic:
            attrs.append('i="1"')
        if r.baseline != 0:
            attrs.append(f'baseline="{r.baseline}"')
        return (
            f'<a:r><a:rPr {" ".join(attrs)}>'
            f'<a:solidFill><a:srgbClr val="{r.color}"/></a:solidFill>'
            f'<a:latin typeface="{r.font}"/>'
            f'<a:ea typeface="{r.font}"/>'
            f'<a:cs typeface="{r.font}"/>'
            f'</a:rPr><a:t>{escape(r.text)}</a:t></a:r>'
        )

    def _para_xml(self, p: Para) -> str:
        ppr_attrs = [f'algn="{p.align}"']
        if p.bullet:
            # 0.64 cm text indent, square bullet placed cleanly at 0.08 cm
            ppr_attrs.append(f'marL="{cm(bullet_mar_l_cm(True))}"')
            ppr_attrs.append(f'indent="{-cm(0.56)}"')
        inner = []
        if p.line_pt > 0:
            inner.append(f'<a:lnSpc><a:spcPts val="{int(round(p.line_pt * 100))}"/></a:lnSpc>')
        if p.space_before_pt > 0:
            inner.append(f'<a:spcBef><a:spcPts val="{int(round(p.space_before_pt * 100))}"/></a:spcBef>')
        if p.space_after_pt > 0:
            inner.append(f'<a:spcAft><a:spcPts val="{int(round(p.space_after_pt * 100))}"/></a:spcAft>')
        if p.bullet:
            inner.append(f'<a:buClr><a:srgbClr val="{p.bullet_color}"/></a:buClr>')
            inner.append('<a:buSzPct val="62000"/>')
            inner.append(f'<a:buFont typeface="{FONT_TABLE}"/>')
            inner.append('<a:buChar char="■"/>')
        else:
            inner.append('<a:buNone/>')
        runs_xml = "".join(self._run_xml(r) for r in p.runs)
        return f'<a:p><a:pPr {" ".join(ppr_attrs)}>{"".join(inner)}</a:pPr>{runs_xml}</a:p>'

    def _ln_xml(
        self,
        line_color: str | None,
        line_pt: float = 0.8,
        dash: str | None = None,
        head_end: tuple[str, str, str] | None = None,
        tail_end: tuple[str, str, str] | None = None,
        round_join: bool = False,
    ) -> str:
        """Build ECMA-376 compliant <a:ln> with strict child order:
        fill -> prstDash -> join -> headEnd -> tailEnd."""
        if not line_color:
            return "<a:ln><a:noFill/></a:ln>"
        ln_w = int(round(line_pt * 12700))
        parts = [f'<a:solidFill><a:srgbClr val="{line_color}"/></a:solidFill>']
        if dash:
            parts.append(f'<a:prstDash val="{dash}"/>')
        if round_join:
            parts.append("<a:round/>")
        if head_end:
            htype, hw, hlen = head_end
            parts.append(f'<a:headEnd type="{htype}" w="{hw}" len="{hlen}"/>')
        if tail_end:
            ttype, tw, tlen = tail_end
            parts.append(f'<a:tailEnd type="{ttype}" w="{tw}" len="{tlen}"/>')
        return f'<a:ln w="{ln_w}">{"".join(parts)}</a:ln>'

    def add_rect(
        self,
        name: str,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str | None = None,
        line_color: str | None = None,
        line_pt: float = 0.8,
        rounded: bool = False,
        adj: int = 2600,
        dash: str | None = None,
        prst: str | None = None,
        record_box: bool = False,
        group: str = "top",
    ) -> None:
        sid = self.next_id()
        if record_box:
            self.boxes.append(BoxRecord(name, x, y, w, h, group=group))
        if prst:
            geom = f'<a:prstGeom prst="{prst}"><a:avLst/></a:prstGeom>'
        elif rounded:
            geom = f'<a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val {adj}"/></a:avLst></a:prstGeom>'
        else:
            geom = '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        fill_xml = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
        ln_xml = self._ln_xml(line_color, line_pt=line_pt, dash=dash)
        self.elements.append(
            f'<p:sp>'
            f'<p:nvSpPr><p:cNvPr id="{sid}" name="{escape(name)}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{cm(x)}" y="{cm(y)}"/><a:ext cx="{cm(w)}" cy="{cm(h)}"/></a:xfrm>'
            f'{geom}{fill_xml}{ln_xml}</p:spPr>'
            f'</p:sp>'
        )

    def add_line(
        self,
        name: str,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str,
        line_pt: float = 1.5,
        dash: str | None = None,
        head_end: tuple[str, str, str] | None = None,
        tail_end: tuple[str, str, str] | None = None,
    ) -> None:
        """Native editable PowerPoint straight line / arrow connector (<p:cxnSp>)."""
        sid = self.next_id()
        x = min(x1, x2)
        y = min(y1, y2)
        w = abs(x2 - x1)
        h = abs(y2 - y1)
        xfrm_attrs = []
        if x2 < x1:
            xfrm_attrs.append('flipH="1"')
        if y2 < y1:
            xfrm_attrs.append('flipV="1"')
        xfrm_open = f'<a:xfrm {" ".join(xfrm_attrs)}>' if xfrm_attrs else "<a:xfrm>"
        ln_xml = self._ln_xml(color, line_pt=line_pt, dash=dash, head_end=head_end, tail_end=tail_end)
        self.elements.append(
            f'<p:cxnSp>'
            f'<p:nvCxnSpPr><p:cNvPr id="{sid}" name="{escape(name)}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>'
            f'<p:spPr>{xfrm_open}<a:off x="{cm(x)}" y="{cm(y)}"/><a:ext cx="{cm(w)}" cy="{cm(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="line"><a:avLst/></a:prstGeom>{ln_xml}</p:spPr>'
            f'</p:cxnSp>'
        )

    def add_elbow2(
        self,
        name: str,
        x_start: float,
        y_start: float,
        x_end: float,
        y_end: float,
        color: str,
        line_pt: float = 1.8,
        dash: str | None = None,
        head_end: tuple[str, str, str] | None = None,
        tail_end: tuple[str, str, str] | None = None,
    ) -> None:
        """Native editable 1-bend L-shaped elbow connector:
        (x_start, y_start) -> (x_end, y_start) -> (x_end, y_end)."""
        sid = self.next_id()
        x = min(x_start, x_end)
        y = min(y_start, y_end)
        w = abs(x_end - x_start)
        h = abs(y_end - y_start)
        xfrm_attrs = []
        if x_end < x_start:
            xfrm_attrs.append('flipH="1"')
        if y_end < y_start:
            xfrm_attrs.append('flipV="1"')
        xfrm_open = f'<a:xfrm {" ".join(xfrm_attrs)}>' if xfrm_attrs else "<a:xfrm>"
        ln_xml = self._ln_xml(color, line_pt=line_pt, dash=dash, head_end=head_end, tail_end=tail_end, round_join=True)
        self.elements.append(
            f'<p:cxnSp>'
            f'<p:nvCxnSpPr><p:cNvPr id="{sid}" name="{escape(name)}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>'
            f'<p:spPr>{xfrm_open}<a:off x="{cm(x)}" y="{cm(y)}"/><a:ext cx="{cm(w)}" cy="{cm(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="bentConnector2"><a:avLst/></a:prstGeom>{ln_xml}</p:spPr>'
            f'</p:cxnSp>'
        )

    def add_elbow3(
        self,
        name: str,
        x_start: float,
        y_start: float,
        x_mid: float,
        x_end: float,
        y_end: float,
        color: str,
        line_pt: float = 1.8,
        dash: str | None = None,
        head_end: tuple[str, str, str] | None = None,
        tail_end: tuple[str, str, str] | None = None,
    ) -> None:
        """Native editable 2-bend Z-shaped elbow connector (x_start < x_mid < x_end):
        (x_start, y_start) -> (x_mid, y_start) -> (x_mid, y_end) -> (x_end, y_end)."""
        sid = self.next_id()
        x = min(x_start, x_end)
        y = min(y_start, y_end)
        w = abs(x_end - x_start)
        h = abs(y_end - y_start)
        adj1 = int(round((abs(x_mid - x_start) / max(w, 0.01)) * 100000.0))
        xfrm_attrs = []
        if x_end < x_start:
            xfrm_attrs.append('flipH="1"')
        if y_end < y_start:
            xfrm_attrs.append('flipV="1"')
        xfrm_open = f'<a:xfrm {" ".join(xfrm_attrs)}>' if xfrm_attrs else "<a:xfrm>"
        ln_xml = self._ln_xml(color, line_pt=line_pt, dash=dash, head_end=head_end, tail_end=tail_end, round_join=True)
        self.elements.append(
            f'<p:cxnSp>'
            f'<p:nvCxnSpPr><p:cNvPr id="{sid}" name="{escape(name)}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>'
            f'<p:spPr>{xfrm_open}<a:off x="{cm(x)}" y="{cm(y)}"/><a:ext cx="{cm(w)}" cy="{cm(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="bentConnector3"><a:avLst><a:gd name="adj1" fmla="val {adj1}"/></a:avLst></a:prstGeom>'
            f'{ln_xml}</p:spPr>'
            f'</p:cxnSp>'
        )

    def add_accent_card_bg(
        self,
        name: str,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str,
        border_color: str,
        bar_color: str,
        bar_w: float = 0.16,
        adj: int = 2400,
        record_box: bool = True,
        group: str = "top",
    ) -> None:
        """Rounded card background + flush inset left accent stripe (never pokes past corner)."""
        self.add_rect(
            name, x, y, w, h,
            fill=fill, line_color=border_color, line_pt=0.85,
            rounded=True, adj=adj, record_box=record_box, group=group,
        )
        corner_r = (adj / 100000.0) * min(w, h)
        inset_y = max(0.06, min(corner_r * 0.65, 0.14))
        self.add_rect(
            f"{name}_LeftBar",
            x + 0.02, y + inset_y, bar_w, max(0.2, h - 2.0 * inset_y),
            fill=bar_color, rounded=True, adj=45000, record_box=False,
        )

    def add_textbox(
        self,
        name: str,
        x: float,
        y: float,
        w: float,
        h: float,
        paras: list[Para],
        fill: str | None = None,
        line_color: str | None = None,
        line_pt: float = 0.8,
        rounded: bool = False,
        adj: int = 2400,
        dash: str | None = None,
        prst: str | None = None,
        pad_lr_cm: float = 0.06,
        pad_tb_cm: float = 0.06,
        anchor: str = "t",
        record_box: bool = True,
        group: str = "top",
        audit_text: bool = True,
    ) -> float:
        sid = self.next_id()
        if record_box:
            self.boxes.append(BoxRecord(name, x, y, w, h, group=group))
        if audit_text:
            nom_h, nom_lines = measure_textbox_height(paras, w, pad_lr_cm, pad_tb_cm, width_safety=1.00, extra_cushion_cm=0.0)
            wst_h, wst_lines = measure_textbox_height(paras, w, pad_lr_cm, pad_tb_cm, width_safety=PROSE_WIDTH_SAFETY, extra_cushion_cm=0.04)
            self.text_audits.append(TextAuditRecord(name, h, nom_h, wst_h, nom_lines, wst_lines))

        if prst:
            geom = f'<a:prstGeom prst="{prst}"><a:avLst/></a:prstGeom>'
        elif rounded:
            geom = f'<a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val {adj}"/></a:avLst></a:prstGeom>'
        else:
            geom = '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        fill_xml = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
        ln_xml = self._ln_xml(line_color, line_pt=line_pt, dash=dash)
        is_shape = bool(prst or rounded or fill or line_color)
        cnv_sp_pr = "<p:cNvSpPr/>" if is_shape else '<p:cNvSpPr txBox="1"/>'
        l_ins = cm(pad_lr_cm)
        t_ins = cm(pad_tb_cm)
        body_xml = "".join(self._para_xml(p) for p in paras)
        self.elements.append(
            f'<p:sp>'
            f'<p:nvSpPr><p:cNvPr id="{sid}" name="{escape(name)}"/>{cnv_sp_pr}<p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{cm(x)}" y="{cm(y)}"/><a:ext cx="{cm(w)}" cy="{cm(h)}"/></a:xfrm>'
            f'{geom}{fill_xml}{ln_xml}</p:spPr>'
            f'<p:txBody><a:bodyPr wrap="square" lIns="{l_ins}" tIns="{t_ins}" rIns="{l_ins}" bIns="{t_ins}" anchor="{anchor}">'
            f'<a:noAutofit/></a:bodyPr><a:lstStyle/>{body_xml}</p:txBody>'
            f'</p:sp>'
        )
        return y + h

    def add_flow_textbox(
        self,
        name: str,
        x: float,
        y: float,
        w: float,
        paras: list[Para],
        pad_lr_cm: float = 0.04,
        pad_tb_cm: float = 0.04,
        extra_cushion_cm: float = 0.16,
        anchor: str = "t",
        record_box: bool = True,
        group: str = "top",
    ) -> float:
        """Auto-size textbox height from AFM metrics + safety cushion and return bottom y."""
        h, _ = measure_textbox_height(
            paras, w, pad_lr_cm=pad_lr_cm, pad_tb_cm=pad_tb_cm,
            width_safety=PROSE_WIDTH_SAFETY, extra_cushion_cm=extra_cushion_cm,
        )
        return self.add_textbox(
            name, x, y, w, h, paras,
            pad_lr_cm=pad_lr_cm, pad_tb_cm=pad_tb_cm,
            anchor=anchor, record_box=record_box, group=group,
        )

    def add_section_header(self, num: str, title: str, x: float, y: float, w: float, group: str = "top") -> float:
        """26pt Bold Times New Roman section header with Navy number badge + Teal/Gray rule."""
        total_h = 1.48
        self.boxes.append(BoxRecord(f"SecHeader_{num}", x, y, w, total_h, group=group))
        self.add_textbox(
            f"SecNum_{num}",
            x, y + 0.04, 1.14, 1.14,
            [Para([Run(num, size=24.0, bold=True, color=C_WHITE, font=FONT_PROSE)], align="ctr", line_pt=26.5)],
            fill=C_NAVY, rounded=True, adj=14000,
            pad_lr_cm=0.02, pad_tb_cm=0.02, anchor="ctr",
            record_box=False, audit_text=True,
        )
        self.add_textbox(
            f"SecTitle_{num}",
            x + 1.42, y - 0.02, w - 1.42, 1.26,
            [Para([Run(title, size=26.0, bold=True, color=C_NAVY, font=FONT_PROSE)], align="l", line_pt=30.0)],
            pad_lr_cm=0.0, pad_tb_cm=0.02, anchor="ctr",
            record_box=False, audit_text=True,
        )
        rule_y = y + 1.28
        self.add_rect(f"SecRuleTeal_{num}", x, rule_y, 4.0, 0.09, fill=C_TEAL)
        self.add_rect(f"SecRuleGray_{num}", x + 4.0, rule_y + 0.025, w - 4.0, 0.04, fill=C_RULE)
        return y + total_h + 0.22

    def add_graphic(
        self,
        name: str,
        graphic: CompiledGraphic,
        x: float,
        y: float,
        max_w: float,
        max_h: float,
        center_x: bool = True,
        allow_upscale: bool = False,
        record_box: bool = True,
        group: str = "top",
    ) -> tuple[float, float, float]:
        w, h = fit_graphic_size(graphic, max_w, max_h, allow_upscale=allow_upscale)
        draw_x = x + (max_w - w) / 2.0 if center_x else x
        if graphic.png_path in self.image_cache:
            rid = self.image_cache[graphic.png_path]
        else:
            rid = f"rId{len(self.images) + 2}"
            media_name = f"image{len(self.images) + 1}.png"
            self.images.append((rid, graphic.png_path, media_name))
            self.image_cache[graphic.png_path] = rid
        sid = self.next_id()
        if record_box:
            self.boxes.append(BoxRecord(name, draw_x, y, w, h, group=group))
        self.elements.append(
            f'<p:pic>'
            f'<p:nvPicPr><p:cNvPr id="{sid}" name="{escape(name)}"/>'
            f'<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="{cm(draw_x)}" y="{cm(y)}"/><a:ext cx="{cm(w)}" cy="{cm(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
            f'</p:pic>'
        )
        return w, h, y + h

    def add_table(
        self,
        name: str,
        x: float,
        y: float,
        col_widths_cm: list[float],
        row_heights_cm: list[float],
        rows: list[list[dict]],
        group: str = "top",
        font: str = FONT_PROSE,
    ) -> float:
        """Native editable PowerPoint table with No-Style binding, full
        merged-cell tcPr borders/fills, and wrap-proof width audit."""
        sid = self.next_id()
        total_w = sum(col_widths_cm)
        total_h = sum(row_heights_cm)
        self.boxes.append(BoxRecord(name, x, y, total_w, total_h, group=group))

        mar_lr_emu = 48000  # 0.133 cm
        mar_tb_emu = 20000  # 0.056 cm
        mar_lr_cm = mar_lr_emu / CM_TO_EMU

        grid_cols = "".join(f'<a:gridCol w="{cm(cw)}"/>' for cw in col_widths_cm)
        tr_xml_list = []

        def _tc_borders_and_fill(cell: dict) -> str:
            ln_parts = ['<a:lnL><a:noFill/></a:lnL>', '<a:lnR><a:noFill/></a:lnR>']
            top_rule = cell.get("top_rule")
            bot_rule = cell.get("bot_rule")
            if top_rule:
                tw, tc = top_rule
                ln_parts.append(f'<a:lnT w="{int(round(tw * 12700))}"><a:solidFill><a:srgbClr val="{tc}"/></a:solidFill></a:lnT>')
            else:
                ln_parts.append('<a:lnT><a:noFill/></a:lnT>')
            if bot_rule:
                bw, bc = bot_rule
                ln_parts.append(f'<a:lnB w="{int(round(bw * 12700))}"><a:solidFill><a:srgbClr val="{bc}"/></a:solidFill></a:lnB>')
            else:
                ln_parts.append('<a:lnB><a:noFill/></a:lnB>')
            bg = cell.get("bg")
            fill_xml = f'<a:solidFill><a:srgbClr val="{bg}"/></a:solidFill>' if bg else "<a:noFill/>"
            return "".join(ln_parts) + fill_xml

        for r_idx, row in enumerate(rows):
            rh_cm = row_heights_cm[r_idx]
            rh = cm(rh_cm)
            tc_xml_list = []
            for c_idx, cell in enumerate(row):
                if cell.get("hMerge") or cell.get("vMerge"):
                    m_attr = 'hMerge="1"' if cell.get("hMerge") else 'vMerge="1"'
                    tc_xml_list.append(
                        f'<a:tc {m_attr}>'
                        f'<a:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="en-US" sz="1200"/></a:p></a:txBody>'
                        f'<a:tcPr marL="{mar_lr_emu}" marR="{mar_lr_emu}" marT="{mar_tb_emu}" marB="{mar_tb_emu}" anchor="ctr">'
                        f'{_tc_borders_and_fill(cell)}</a:tcPr>'
                        f'</a:tc>'
                    )
                    continue

                attrs = []
                gspan = cell.get("gridSpan", 1)
                rspan = cell.get("rowSpan", 1)
                if gspan > 1:
                    attrs.append(f'gridSpan="{gspan}"')
                if rspan > 1:
                    attrs.append(f'rowSpan="{rspan}"')
                attr_str = (" " + " ".join(attrs)) if attrs else ""

                text = cell.get("text", "")
                align = cell.get("align", "r")
                bold = cell.get("bold", False)
                color = cell.get("color", C_INK)
                size = cell.get("size", 13.8)
                line_pt = max(size * 1.18, 16.4)

                # Width & height safety audit on every cell
                span_w = sum(col_widths_cm[c_idx:c_idx + gspan])
                inner_w = span_w - 2.0 * mar_lr_cm
                lines = text.split("\n")
                for ln in lines:
                    est_w = METRICS.text_width_cm(ln, font, bold, False, size) * TABLE_WIDTH_SAFETY
                    if est_w > inner_w:
                        self.table_warnings.append(
                            f"{name}[r{r_idx},c{c_idx}] '{ln}' worst_w={est_w:.2f}cm > inner_w={inner_w:.2f}cm"
                        )
                span_h = sum(row_heights_cm[r_idx:r_idx + rspan])
                need_h = len(lines) * pt_to_cm(line_pt) + 2.0 * (mar_tb_emu / CM_TO_EMU)
                if need_h > span_h:
                    self.table_warnings.append(
                        f"{name}[r{r_idx},c{c_idx}] need_h={need_h:.2f}cm > span_h={span_h:.2f}cm"
                    )

                p_xml = "".join(
                    self._para_xml(Para([Run(ln, size=size, bold=bold, color=color, font=font)], align=align, line_pt=line_pt))
                    for ln in lines
                )
                tc_xml_list.append(
                    f'<a:tc{attr_str}>'
                    f'<a:txBody><a:bodyPr anchor="ctr"/><a:lstStyle/>{p_xml}</a:txBody>'
                    f'<a:tcPr marL="{mar_lr_emu}" marR="{mar_lr_emu}" marT="{mar_tb_emu}" marB="{mar_tb_emu}" anchor="ctr">'
                    f'{_tc_borders_and_fill(cell)}</a:tcPr>'
                    f'</a:tc>'
                )
            tr_xml_list.append(f'<a:tr h="{rh}">{"".join(tc_xml_list)}</a:tr>')

        self.elements.append(
            f'<p:graphicFrame>'
            f'<p:nvGraphicFramePr><p:cNvPr id="{sid}" name="{escape(name)}"/>'
            f'<p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>'
            f'<p:xfrm><a:off x="{cm(x)}" y="{cm(y)}"/><a:ext cx="{cm(total_w)}" cy="{cm(total_h)}"/></p:xfrm>'
            f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">'
            f'<a:tbl><a:tblPr firstRow="0" bandRow="0">'
            f'<a:tableStyleId>{NO_STYLE_TABLE_GUID}</a:tableStyleId>'
            f'</a:tblPr><a:tblGrid>{grid_cols}</a:tblGrid>{"".join(tr_xml_list)}</a:tbl>'
            f'</a:graphicData></a:graphic>'
            f'</p:graphicFrame>'
        )
        return y + total_h

    def audit_layout(self) -> None:
        """Hard checks: canvas bounds, zero pairwise overlap, zero text overflow, zero table wrap."""
        errors: list[str] = []

        # 1. Bounds check
        max_bottom = 0.0
        for b in self.boxes:
            if b.x < -0.01 or b.y < -0.01 or b.x + b.w > SLIDE_W_CM + 0.01 or b.y + b.h > SLIDE_H_CM + 0.01:
                errors.append(f"OUT OF BOUNDS: {b.name} ({b.x:.2f}, {b.y:.2f}, {b.w:.2f}, {b.h:.2f})")
            if b.y + b.h > SLIDE_H_CM - MARGIN_BOT_CM + 0.05:
                errors.append(f"BOTTOM MARGIN BREACH: {b.name} bottom={b.y + b.h:.2f}cm > {SLIDE_H_CM - MARGIN_BOT_CM:.2f}cm")
            max_bottom = max(max_bottom, b.y + b.h)

        # 2. Pairwise overlap check within same group
        for i in range(len(self.boxes)):
            a = self.boxes[i]
            for j in range(i + 1, len(self.boxes)):
                b = self.boxes[j]
                if a.group != b.group:
                    continue
                ox = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
                oy = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
                if ox > 0.02 and oy > 0.02:
                    errors.append(
                        f"OVERLAP ({ox:.2f}x{oy:.2f}cm): {a.name} [{a.x:.2f}..{a.x+a.w:.2f}, {a.y:.2f}..{a.y+a.h:.2f}] "
                        f"vs {b.name} [{b.x:.2f}..{b.x+b.w:.2f}, {b.y:.2f}..{b.y+b.h:.2f}]"
                    )

        # 3. Worst-case (+5% font width) text overflow check
        for ta in self.text_audits:
            if ta.worst_h > ta.box_h + 0.01:
                errors.append(
                    f"TEXT OVERFLOW: {ta.name} worst_h={ta.worst_h:.2f}cm > box_h={ta.box_h:.2f}cm "
                    f"(nom={ta.nominal_lines}, worst={ta.worst_lines})"
                )

        # 4. Table cell width/height check
        for tw in self.table_warnings:
            errors.append(f"TABLE WRAP/CLIP: {tw}")

        if errors:
            raise RuntimeError("Layout audit FAILED:\n  - " + "\n  - ".join(errors))

        min_slack = min((ta.box_h - ta.worst_h) for ta in self.text_audits)
        print(
            f"[Audit PASS] {len(self.boxes)} layout boxes (0 overlaps), "
            f"{len(self.text_audits)} textboxes (0 overflows, min worst-case slack = +{min_slack:.2f} cm), "
            f"max bottom = {max_bottom:.2f} / {SLIDE_H_CM:.2f} cm"
        )
        print(
            f"[Audit Info] AFM loaded={METRICS.afm_loaded}, "
            f"native shapes={len(self.elements)}, embedded 350-DPI graphics={len(self.images)}"
        )
        for ta in self.text_audits:
            if ta.nominal_lines != ta.worst_lines:
                print(
                    f"  [Wrap Cushion] {ta.name:20s}: nom={ta.nominal_lines} ({ta.nominal_h:.2f}cm) "
                    f"-> worst(+8%)={ta.worst_lines} ({ta.worst_h:.2f}cm), allocated={ta.box_h:.2f}cm"
                )


def build_ooxml_pptx(sb: SlideBuilder, out_pptx: Path) -> None:
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
  <Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>
  <Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>
  <Override PartName="/ppt/slides/slide1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>
  <Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>
  <Override PartName="/ppt/presProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presProps+xml"/>
  <Override PartName="/ppt/viewProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.viewProps+xml"/>
  <Override PartName="/ppt/tableStyles.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.tableStyles+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""

    root_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""

    core_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
                   xmlns:dc="http://purl.org/dc/elements/1.1/">
  <dc:title>Counterfactual Prefix-Action Tabu Decoding — AIAA 4051 Project 6 Poster</dc:title>
  <dc:creator>Zihong Zhu, Yiyang Cai, Kedao Feng</dc:creator>
</cp:coreProperties>"""

    app_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">
  <Application>AIAA 4051 Poster Builder</Application>
  <Slides>1</Slides>
</Properties>"""

    pres_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
                xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
                saveSubsetFonts="1">
  <p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>
  <p:sldIdLst><p:sldId id="256" r:id="rId2"/></p:sldIdLst>
  <p:sldSz cx="{cm(SLIDE_W_CM)}" cy="{cm(SLIDE_H_CM)}" type="custom"/>
  <p:notesSz cx="{cm(SLIDE_W_CM)}" cy="{cm(SLIDE_H_CM)}"/>
</p:presentation>"""

    pres_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide1.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/presProps" Target="presProps.xml"/>
  <Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/viewProps" Target="viewProps.xml"/>
  <Relationship Id="rId5" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="theme/theme1.xml"/>
  <Relationship Id="rId6" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/tableStyles" Target="tableStyles.xml"/>
</Relationships>"""

    pres_props = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentationPr xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
                  xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
                  xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"/>"""

    view_props = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:viewPr xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
          xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
          xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:normalViewPr><p:restoredLeft sz="15620"/><p:restoredTop sz="94660"/></p:normalViewPr>
  <p:slideViewPr><p:cSldViewPr><p:cViewPr><p:scale><a:sx n="100" d="100"/><a:sy n="100" d="100"/></p:scale><p:origin x="0" y="0"/></p:cViewPr></p:cSldViewPr></p:slideViewPr>
</p:viewPr>"""

    table_styles = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:tblStyleLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" def="{NO_STYLE_TABLE_GUID}"/>"""

    theme_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="AIAA4051Theme">
  <a:themeElements>
    <a:clrScheme name="AIAA4051">
      <a:dk1><a:srgbClr val="{C_INK}"/></a:dk1>
      <a:lt1><a:srgbClr val="{C_WHITE}"/></a:lt1>
      <a:dk2><a:srgbClr val="{C_NAVY}"/></a:dk2>
      <a:lt2><a:srgbClr val="{C_SOFTBG}"/></a:lt2>
      <a:accent1><a:srgbClr val="{C_NAVY}"/></a:accent1>
      <a:accent2><a:srgbClr val="{C_TEAL}"/></a:accent2>
      <a:accent3><a:srgbClr val="{C_CRIMSON}"/></a:accent3>
      <a:accent4><a:srgbClr val="{C_SLATE}"/></a:accent4>
      <a:accent5><a:srgbClr val="C27803"/></a:accent5>
      <a:accent6><a:srgbClr val="{C_RULE}"/></a:accent6>
      <a:hlink><a:srgbClr val="{C_TEAL}"/></a:hlink>
      <a:folHlink><a:srgbClr val="{C_NAVY}"/></a:folHlink>
    </a:clrScheme>
    <a:fontScheme name="AcademicTimes">
      <a:majorFont><a:latin typeface="{FONT_PROSE}"/><a:ea typeface="{FONT_PROSE}"/><a:cs typeface="{FONT_PROSE}"/></a:majorFont>
      <a:minorFont><a:latin typeface="{FONT_PROSE}"/><a:ea typeface="{FONT_PROSE}"/><a:cs typeface="{FONT_PROSE}"/></a:minorFont>
    </a:fontScheme>
    <a:fmtScheme name="Clean">
      <a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>
      <a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="19050"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="25400"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>
      <a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>
      <a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst>
    </a:fmtScheme>
  </a:themeElements>
</a:theme>"""

    slide_master = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
             xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
             xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:bg><p:bgPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
    </p:spTree>
  </p:cSld>
  <p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>
  <p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>
</p:sldMaster>"""

    master_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>
</Relationships>"""

    slide_layout = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
             xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
             xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank">
  <p:cSld name="Blank">
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
    </p:spTree>
  </p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sldLayout>"""

    layout_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>
</Relationships>"""

    slide_rels_items = [
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
    ]
    for rid, _, media_name in sb.images:
        slide_rels_items.append(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{media_name}"/>'
        )
    slide_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n  '
        + "\n  ".join(slide_rels_items)
        + "\n</Relationships>"
    )

    slide1_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">\n'
        '<p:cSld>\n'
        '<p:bg><p:bgPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>\n'
        '<p:spTree>\n'
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>\n'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>\n'
        + "\n".join(sb.elements)
        + "\n</p:spTree>\n</p:cSld>\n<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>\n</p:sld>"
    )

    xml_files = {
        "[Content_Types].xml": content_types,
        "_rels/.rels": root_rels,
        "docProps/core.xml": core_xml,
        "docProps/app.xml": app_xml,
        "ppt/presentation.xml": pres_xml,
        "ppt/_rels/presentation.xml.rels": pres_rels,
        "ppt/presProps.xml": pres_props,
        "ppt/viewProps.xml": view_props,
        "ppt/tableStyles.xml": table_styles,
        "ppt/theme/theme1.xml": theme_xml,
        "ppt/slideMasters/slideMaster1.xml": slide_master,
        "ppt/slideMasters/_rels/slideMaster1.xml.rels": master_rels,
        "ppt/slideLayouts/slideLayout1.xml": slide_layout,
        "ppt/slideLayouts/_rels/slideLayout1.xml.rels": layout_rels,
        "ppt/slides/slide1.xml": slide1_xml,
        "ppt/slides/_rels/slide1.xml.rels": slide_rels,
    }

    for content in xml_files.values():
        ET.fromstring(content.encode("utf-8"))

    with zipfile.ZipFile(out_pptx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, content in xml_files.items():
            zf.writestr(fname, content.encode("utf-8"))
        for _, png_path, media_name in sb.images:
            zf.write(png_path, f"ppt/media/{media_name}")


# ============================================================================
# Native Editable Diagram Builders (Figure 1 & Figure 2 — 100% PPTX Shapes)
# Every card, grid cell, obstacle, arrow, badge, pill & label is independently
# clickable and editable in PowerPoint / WPS with exact 1:1 TikZ geometry.
# ============================================================================

def render_fig1_native(sb: SlideBuilder, x: float, y: float, w: float, grp: str) -> float:
    """Native editable PowerPoint version of Figure 1 (fig0_problem.tex)."""
    fig_w = 24.62
    fig_h = 8.55
    ox = x + (w - fig_w) / 2.0
    oy = y + 0.04
    sb.boxes.append(BoxRecord("Fig1_Problem_Native", ox, oy, fig_w, fig_h, group=grp))

    def px(tx: float) -> float:
        return ox + tx

    def py(ty: float) -> float:
        return oy + (fig_h - ty)

    def rbox(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float, float, float]:
        return px(x1), py(y2), x2 - x1, y2 - y1

    c_teal_dk = mix_hex(C_TEAL, 85, C_BLACK)
    c_teal_arr = mix_hex(C_TEAL, 90, C_BLACK)
    c_obs_fill = mix_hex(C_SLATE, 72)
    c_obs_edge = mix_hex(C_SLATE, 90)
    c_path_fill = mix_hex(C_TEAL, 13)
    c_grid_ln = mix_hex(C_GRAY, 38)
    c_grid_path_ln = mix_hex(C_GRAY, 35)
    c_arr_slate = mix_hex(C_SLATE, 85)
    c_arr_dbl = mix_hex(C_SLATE, 80)

    # -------- ROW 1 LEFT: ENLARGED 6x6 GROUNDED GRID CARD --------
    gx, gy, gw, gh = rbox(0.00, 2.25, 10.55, 8.55)
    sb.add_rect(
        "Fig1_GridCardBG", gx, gy, gw, gh,
        fill=C_WHITE, line_color=mix_hex(C_SLATE, 40), line_pt=1.15,
        rounded=True, adj=round_adj(gw, gh, 6.0),
    )

    u = 0.80
    g0x, g0y = 3.00, 3.04

    def gpx(gx_u: float) -> float:
        return px(g0x + gx_u * u)

    def gpy(gy_u: float) -> float:
        return py(g0y + gy_u * u)

    def cell_box(r: int, c: int) -> tuple[float, float, float, float]:
        return gpx(c), gpy(6 - r), u, u

    # White grid canvas
    sb.add_rect("Fig1_GridBase", gpx(0), gpy(6), 6 * u, 6 * u, fill=C_WHITE)

    # 5 individually editable shaded optimal-path cells (under grid lines)
    for r, c in [(0, 1), (0, 2), (1, 2), (2, 2), (3, 2)]:
        cx, cy, cw, ch = cell_box(r, c)
        sb.add_rect(f"Fig1_PathCell_{r}_{c}", cx, cy, cw, ch, fill=c_path_fill, line_color=c_grid_path_ln, line_pt=0.5)

    # Internal 6x6 grid lines (5 vertical + 5 horizontal)
    for i in range(1, 6):
        sb.add_line(f"Fig1_GridV_{i}", gpx(i), gpy(6), gpx(i), gpy(0), color=c_grid_ln, line_pt=0.6)
        sb.add_line(f"Fig1_GridH_{i}", gpx(0), gpy(i), gpx(6), gpy(i), color=c_grid_ln, line_pt=0.6)

    # Crisp outer grid frame
    sb.add_rect("Fig1_GridFrame", gpx(0), gpy(6), 6 * u, 6 * u, fill=None, line_color=c_obs_edge, line_pt=1.45)

    # 5 individually editable obstacle cells (above grid lines for 1-click editing)
    for r, c in [(1, 0), (1, 1), (2, 3), (4, 1), (4, 4)]:
        cx, cy, cw, ch = cell_box(r, c)
        sb.add_rect(f"Fig1_Obs_{r}_{c}", cx, cy, cw, ch, fill=c_obs_fill, line_color=c_obs_edge, line_pt=0.75)

    # 0..5 Column & Row coordinate labels (Times New Roman)
    for c in range(6):
        sb.add_textbox(
            f"Fig1_ColLbl_{c}", gpx(c + 0.5) - 0.34, gpy(6.32) - 0.25, 0.68, 0.50,
            [Para([Run(str(c), size=12.5, bold=True, color=C_SLATE, font=FONT_PROSE)], align="ctr", line_pt=14.5)],
            pad_lr_cm=0.0, pad_tb_cm=0.0, anchor="ctr", record_box=False, audit_text=False,
        )
    for r in range(6):
        sb.add_textbox(
            f"Fig1_RowLbl_{r}", gpx(-0.36) - 0.26, gpy(5.5 - r) - 0.25, 0.52, 0.50,
            [Para([Run(str(r), size=12.5, bold=True, color=C_SLATE, font=FONT_PROSE)], align="ctr", line_pt=14.5)],
            pad_lr_cm=0.0, pad_tb_cm=0.0, anchor="ctr", record_box=False, audit_text=False,
        )

    # 6 individually editable 1-to-1 optimal step arrows (right, right, down, down, down, right)
    step_arrows = [
        (0.86, 5.50, 1.60, 5.50),
        (1.70, 5.50, 2.56, 5.50),
        (2.50, 5.36, 2.50, 4.46),
        (2.50, 4.36, 2.50, 3.46),
        (2.50, 3.36, 2.50, 2.46),
        (2.60, 2.50, 3.14, 2.50),
    ]
    for idx, (x1u, y1u, x2u, y2u) in enumerate(step_arrows, 1):
        sb.add_line(
            f"Fig1_StepArrow_{idx}", gpx(x1u), gpy(y1u), gpx(x2u), gpy(y2u),
            color=c_teal_arr, line_pt=2.0, tail_end=("stealth", "sm", "med"),
        )

    # Start (blue circle S) & Goal (teal 5-point star + G label)
    s_d = 0.66
    sb.add_textbox(
        "Fig1_StartMarker", gpx(0.5) - s_d / 2.0, gpy(5.5) - s_d / 2.0, s_d, s_d,
        [Para([Run("S", size=13.0, bold=True, color=C_WHITE, font=FONT_PROSE)], align="ctr", line_pt=14.5)],
        fill=C_NAVY, prst="ellipse", pad_lr_cm=0.0, pad_tb_cm=0.0, anchor="ctr",
        record_box=False, audit_text=False,
    )
    star_d = 0.72
    sb.add_rect(
        "Fig1_GoalStar", gpx(3.5) - star_d / 2.0, gpy(2.5) - star_d / 2.0, star_d, star_d,
        fill=C_TEAL, prst="star5",
    )
    sb.add_textbox(
        "Fig1_GoalLabel", gpx(3.5) - 0.30, gpy(1.90) - 0.22, 0.60, 0.44,
        [Para([Run("G", size=12.0, bold=True, color=c_teal_dk, font=FONT_PROSE)], align="ctr", line_pt=13.5)],
        pad_lr_cm=0.0, pad_tb_cm=0.0, anchor="ctr", record_box=False, audit_text=False,
    )

    # Compact Legend centered inside bottom of Grid card (Times New Roman 12.4pt Ink)
    ly = py(2.62)
    sb.add_textbox(
        "Fig1_LegStartIcon", px(0.84), ly - 0.20, 0.40, 0.40,
        [Para([Run("S", size=9.6, bold=True, color=C_WHITE, font=FONT_PROSE)], align="ctr", line_pt=11.0)],
        fill=C_NAVY, prst="ellipse", pad_lr_cm=0.0, pad_tb_cm=0.0, anchor="ctr",
        record_box=False, audit_text=False,
    )
    sb.add_textbox(
        "Fig1_LegStartTxt", px(1.28), ly - 0.32, 1.24, 0.64,
        [Para([Run("Start", size=12.4, color=C_INK, font=FONT_PROSE)], align="l", line_pt=14.8)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, anchor="ctr", record_box=True, group="fig1_leg",
    )
    sb.add_rect("Fig1_LegGoalIcon", px(2.58), ly - 0.21, 0.42, 0.42, fill=C_TEAL, prst="star5")
    sb.add_textbox(
        "Fig1_LegGoalTxt", px(3.04), ly - 0.32, 1.18, 0.64,
        [Para([Run("Goal", size=12.4, color=C_INK, font=FONT_PROSE)], align="l", line_pt=14.8)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, anchor="ctr", record_box=True, group="fig1_leg",
    )
    sb.add_rect("Fig1_LegObsIcon", px(4.28), ly - 0.15, 0.30, 0.30, fill=c_obs_fill)
    sb.add_textbox(
        "Fig1_LegObsTxt", px(4.64), ly - 0.32, 1.98, 0.64,
        [Para([Run("Obstacle", size=12.4, color=C_INK, font=FONT_PROSE)], align="l", line_pt=14.8)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, anchor="ctr", record_box=True, group="fig1_leg",
    )
    sb.add_line(
        "Fig1_LegOptIcon", px(6.72), ly, px(7.24), ly,
        color=c_teal_arr, line_pt=1.8, tail_end=("stealth", "sm", "med"),
    )
    sb.add_textbox(
        "Fig1_LegOptTxt", px(7.30), ly - 0.32, 2.95, 0.64,
        [Para([
            Run("Optimal (", size=12.4, color=C_INK, font=FONT_PROSE),
            Run("L", size=12.4, italic=True, color=C_INK, font=FONT_PROSE),
            Run("*", size=12.4, baseline=30000, color=C_INK, font=FONT_PROSE),
            Run(")", size=12.4, color=C_INK, font=FONT_PROSE),
        ], align="l", line_pt=14.8)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, anchor="ctr", record_box=True, group="fig1_leg",
    )

    # Double-headed grounding connector between Grid & I/O Cards
    sb.add_line(
        "Fig1_GridIOArrow", px(10.72), py(5.40), px(11.58), py(5.40),
        color=c_arr_dbl, line_pt=2.2,
        head_end=("stealth", "med", "med"), tail_end=("stealth", "med", "med"),
    )

    # -------- ROW 1 RIGHT TOP: 1. STRUCTURED TASK INPUT (Neutral Surface, Navy Heading & Keys, Ink Values) --------
    ix, iy, iw, ih = rbox(11.75, 5.02, 24.62, 8.55)
    sb.add_rect(
        "Fig1_InputCardBG", ix, iy, iw, ih,
        fill=C_SOFTBG, line_color=mix_hex(C_NAVY, 55), line_pt=1.25,
        rounded=True, adj=round_adj(iw, ih, 6.0),
    )
    sb.add_textbox(
        "Fig1_InputTitle", px(12.10), py(8.42), 12.22, 0.72,
        [Para([
            Run("1. Structured Task Input (0-based [", size=15.0, bold=True, color=C_NAVY, font=FONT_PROSE),
            Run("r", size=15.0, italic=True, bold=True, color=C_NAVY, font=FONT_PROSE),
            Run(", ", size=15.0, bold=True, color=C_NAVY, font=FONT_PROSE),
            Run("c", size=15.0, italic=True, bold=True, color=C_NAVY, font=FONT_PROSE),
            Run("])", size=15.0, bold=True, color=C_NAVY, font=FONT_PROSE),
        ], align="l", line_pt=18.0)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, anchor="ctr", record_box=True, group="fig1_input",
    )
    sb.add_line("Fig1_InputDivider", px(12.12), py(7.62), px(24.26), py(7.62), color=mix_hex(C_NAVY, 25), line_pt=0.8)
    sb.add_textbox(
        "Fig1_InputFields", px(12.10), py(7.48), 12.26, 2.36,
        [
            Para([
                Run("Size: ", size=13.6, bold=True, color=C_NAVY, font=FONT_PROSE),
                Run("6×6      ", size=13.6, color=C_INK, font=FONT_PROSE),
                Run("Start: ", size=13.6, bold=True, color=C_NAVY, font=FONT_PROSE),
                Run("[0, 0]      ", size=13.6, color=C_INK, font=FONT_PROSE),
                Run("Goal: ", size=13.6, bold=True, color=C_NAVY, font=FONT_PROSE),
                Run("[3, 3]", size=13.6, color=C_INK, font=FONT_PROSE),
            ], align="l", line_pt=17.8, space_after_pt=4.5),
            Para([
                Run("Obstacles: ", size=13.6, bold=True, color=C_NAVY, font=FONT_PROSE),
                Run("[1, 0],  [1, 1],  [2, 3],  [4, 1],  [4, 4]", size=13.6, color=C_INK, font=FONT_PROSE),
            ], align="l", line_pt=17.8, space_after_pt=4.5),
            Para([
                Run("Action Space: ", size=13.6, bold=True, color=C_NAVY, font=FONT_PROSE),
                Run("{up,  down,  left,  right}", size=13.6, color=C_INK, font=FONT_PROSE),
            ], align="l", line_pt=17.8),
        ],
        pad_lr_cm=0.02, pad_tb_cm=0.02, anchor="t", record_box=True, group="fig1_input",
    )

    # Downward arrow Input -> Output
    sb.add_line(
        "Fig1_IO_DownArrow", px(18.18), py(4.92), px(18.18), py(4.44),
        color=c_arr_slate, line_pt=2.2, tail_end=("stealth", "med", "med"),
    )

    # -------- ROW 1 RIGHT BOTTOM: 2. EXECUTABLE OUTPUT (Teal Emphasis Fill, Unified Navy Heading) --------
    ox2, oy2, ow2, oh2 = rbox(11.75, 2.25, 24.62, 4.34)
    sb.add_rect(
        "Fig1_OutputCardBG", ox2, oy2, ow2, oh2,
        fill=mix_hex(C_TEAL, 7), line_color=mix_hex(C_TEAL, 85), line_pt=1.45,
        rounded=True, adj=round_adj(ow2, oh2, 6.0),
    )
    sb.add_textbox(
        "Fig1_OutputTitle", px(12.10), py(4.22), 12.22, 0.72,
        [Para([
            Run("2. Executable Action Sequence Output (", size=15.0, bold=True, color=C_NAVY, font=FONT_PROSE),
            Run("L", size=15.0, italic=True, bold=True, color=C_NAVY, font=FONT_PROSE),
            Run("*", size=15.0, bold=True, baseline=30000, color=C_NAVY, font=FONT_PROSE),
            Run(" = 6)", size=15.0, bold=True, color=C_NAVY, font=FONT_PROSE),
        ], align="l", line_pt=18.0)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, anchor="ctr", record_box=True, group="fig1_out",
    )
    pill_w, pill_h = 11.40, 0.88
    sb.add_textbox(
        "Fig1_ActionPill", px(18.18) - pill_w / 2.0, py(2.88) - pill_h / 2.0, pill_w, pill_h,
        [Para([Run("right   right   down   down   down   right", size=13.8, bold=True, color=C_INK, font=FONT_PROSE)],
              align="ctr", line_pt=16.8)],
        fill=C_WHITE, line_color=mix_hex(C_TEAL, 65), line_pt=1.0,
        rounded=True, adj=round_adj(pill_w, pill_h, 4.0),
        pad_lr_cm=0.10, pad_tb_cm=0.04, anchor="ctr", record_box=True, group="fig1_out",
    )

    # -------- ROW 2 FULL-WIDTH: 3. EXECUTION CRITERIA (Uniform Navy Headings + Ink 13.6pt Body) --------
    cx0, cy0, cw0, ch0 = rbox(0.00, 0.00, 24.62, 1.92)
    sb.add_rect(
        "Fig1_CriteriaBarBG", cx0, cy0, cw0, ch0,
        fill=C_SOFTBG, line_color=mix_hex(C_SLATE, 45), line_pt=1.15,
        rounded=True, adj=round_adj(cw0, ch0, 5.5),
    )
    sb.add_textbox(
        "Fig1_CriteriaLabel", px(0.28), py(1.76), 3.22, 1.60,
        [
            Para([Run("3. Execution", size=14.4, bold=True, color=C_NAVY, font=FONT_PROSE)], align="l", line_pt=17.5),
            Para([Run("Criteria", size=14.4, bold=True, color=C_NAVY, font=FONT_PROSE)], align="l", line_pt=17.5),
        ],
        pad_lr_cm=0.04, pad_tb_cm=0.04, anchor="ctr", record_box=True, group="fig1_crit",
    )

    crit_border = mix_hex(C_NAVY, 35)
    crit_cards = [
        ("Fig1_Crit_Feasible", 3.65, 10.35, "Feasible", [
            Run("Stays in bounds & avoids ", size=13.6, color=C_INK, font=FONT_PROSE),
            Run("O", size=13.6, italic=True, color=C_INK, font=FONT_PROSE),
        ]),
        ("Fig1_Crit_Success", 10.65, 17.35, "Successful (SR)", [
            Run("Feasible & ends at Goal ", size=13.6, color=C_INK, font=FONT_PROSE),
            Run("g", size=13.6, italic=True, color=C_INK, font=FONT_PROSE),
        ]),
        ("Fig1_Crit_Optimal", 17.65, 24.35, "Optimal (Opt)", [
            Run("Successful at BFS length ", size=13.6, color=C_INK, font=FONT_PROSE),
            Run("L", size=13.6, italic=True, color=C_INK, font=FONT_PROSE),
            Run("*", size=13.6, baseline=30000, color=C_INK, font=FONT_PROSE),
        ]),
    ]
    for cname, x1, x2, hdr_txt, sub_runs in crit_cards:
        bx, by, bw, bh = rbox(x1, 0.24, x2, 1.68)
        sb.add_textbox(
            cname, bx, by, bw, bh,
            [
                Para([
                    Run("✓ ", size=13.6, bold=True, color=c_teal_dk, font=FONT_PROSE),
                    Run(hdr_txt, size=13.6, bold=True, color=C_NAVY, font=FONT_PROSE),
                ], align="ctr", line_pt=16.4, space_after_pt=2.0),
                Para(sub_runs, align="ctr", line_pt=16.4),
            ],
            fill=C_WHITE, line_color=crit_border, line_pt=0.95,
            rounded=True, adj=round_adj(bw, bh, 4.5),
            pad_lr_cm=0.06, pad_tb_cm=0.04, anchor="ctr", record_box=True, group="fig1_crit",
        )

    return y + fig_h + 0.08


def render_fig2_native(sb: SlideBuilder, x: float, y: float, w: float, grp: str) -> float:
    """Native editable PowerPoint version of Figure 2 (fig1_pipeline.tex):
    Unified Times New Roman, logical container fills, uniform horizontal heading/body
    colors & sizes, and explicit Parallel Fork arrow connecting [GEN] a^(0) to Arm S."""
    fig_w = 24.60
    fig_h = 10.12
    ox = x + (w - fig_w) / 2.0
    oy = y + 0.04
    sb.boxes.append(BoxRecord("Fig2_Architecture_Native", ox, oy, fig_w, fig_h, group=grp))

    def px(tx: float) -> float:
        return ox + tx

    def py(ty: float) -> float:
        return oy + (-ty)

    def cbox(cx_t: float, cy_t: float, bw: float, bh: float) -> tuple[float, float, float, float]:
        return px(cx_t) - bw / 2.0, py(cy_t) - bh / 2.0, bw, bh

    c_teal_80 = mix_hex(C_TEAL, 80, C_BLACK)
    c_teal_85 = mix_hex(C_TEAL, 85, C_BLACK)
    c_teal_90 = mix_hex(C_TEAL, 90, C_BLACK)
    c_navy_80 = mix_hex(C_NAVY, 80, C_BLACK)
    c_navy_90 = mix_hex(C_NAVY, 90, C_BLACK)
    c_slate_75 = mix_hex(C_SLATE, 75, C_BLACK)
    c_crim_80 = mix_hex(C_CRIMSON, 80, C_BLACK)
    c_amber_85 = mix_hex(C_AMBER, 85, C_BLACK)
    c_amber_90 = mix_hex(C_AMBER, 90, C_BLACK)

    # ================= UPPER CONTAINER: ARM E (HERO CLOSED LOOP) =================
    sb.add_rect(
        "Fig2_HeroBG", px(0.00), py(0.00), 24.60, 7.32,
        fill=mix_hex(C_TEAL, 3.5), line_color=c_teal_80, line_pt=1.55,
        rounded=True, adj=round_adj(24.60, 7.32, 6.0),
    )
    hp_w, hp_h = 14.90, 0.68
    sb.add_textbox(
        "Fig2_HeroPill", px(0.35), py(-0.20), hp_w, hp_h,
        [Para([Run("Arm E (Hero): Unified GVR + CPAT Hard Prefix-Trie Decoding",
                   size=13.4, bold=True, color=C_NAVY, font=FONT_PROSE)], align="ctr", line_pt=15.8)],
        fill=mix_hex(C_TEAL, 13), line_color=c_teal_85, line_pt=1.0,
        rounded=True, adj=round_adj(hp_w, hp_h, 4.5),
        pad_lr_cm=0.10, pad_tb_cm=0.04, anchor="ctr", record_box=True, group="fig2_hero_top",
    )

    # 1. Input Grid Task node (White neutral card; Navy Bold 14pt title + Ink 12.4pt body)
    bx, by, bw, bh = cbox(1.92, -2.40, 3.15, 1.88)
    sb.add_textbox(
        "Fig2_GridTask", bx, by, bw, bh,
        [
            Para([Run("Grid Task", size=14.0, bold=True, color=C_NAVY, font=FONT_PROSE)],
                 align="ctr", line_pt=16.2, space_after_pt=2.5),
            Para([
                Run("6×6 (", size=12.4, color=C_INK, font=FONT_PROSE),
                Run("s", size=12.4, italic=True, color=C_INK, font=FONT_PROSE),
                Run(", ", size=12.4, color=C_INK, font=FONT_PROSE),
                Run("g", size=12.4, italic=True, color=C_INK, font=FONT_PROSE),
                Run(", ", size=12.4, color=C_INK, font=FONT_PROSE),
                Run("O", size=12.4, italic=True, color=C_INK, font=FONT_PROSE),
                Run(")", size=12.4, color=C_INK, font=FONT_PROSE),
            ], align="ctr", line_pt=15.0),
        ],
        fill=C_WHITE, line_color=c_slate_75, line_pt=1.25,
        rounded=True, adj=round_adj(bw, bh, 5.0),
        pad_lr_cm=0.06, pad_tb_cm=0.06, anchor="ctr", record_box=True, group="fig2_row1",
    )

    # 2. Central Hub: Unified Flan-T5-base (Navy tint spotlights shared neural core)
    mx, my, mw, mh = cbox(7.45, -2.40, 6.15, 2.45)
    sb.add_rect(
        "Fig2_ModelHubBG", mx, my, mw, mh,
        fill=mix_hex(C_NAVY, 8), line_color=c_navy_90, line_pt=1.7,
        rounded=True, adj=round_adj(mw, mh, 5.5),
        record_box=True, group="fig2_row1",
    )
    sb.add_textbox(
        "Fig2_ModelTitle", px(7.45) - 2.90, py(-1.24), 5.80, 0.68,
        [Para([Run("Unified Flan-T5-base", size=14.0, bold=True, color=C_NAVY, font=FONT_PROSE)],
              align="ctr", line_pt=16.2)],
        pad_lr_cm=0.04, pad_tb_cm=0.02, anchor="ctr", record_box=True, group="fig2_hub",
    )
    sb.add_textbox(
        "Fig2_ModelSub", px(7.45) - 3.00, py(-1.94), 6.00, 0.62,
        [Para([Run("247.6M · 1 Shared Checkpoint", size=12.4, color=C_INK, font=FONT_PROSE)],
              align="ctr", line_pt=14.8)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, anchor="ctr", record_box=True, group="fig2_hub",
    )
    sb.add_textbox(
        "Fig2_TagGEN", px(4.74), py(-2.74), 1.46, 0.64,
        [Para([Run("[GEN]", size=12.0, bold=True, color=C_NAVY, font=FONT_PROSE)], align="ctr", line_pt=14.2)],
        fill=mix_hex(C_NAVY, 12), line_color=c_navy_80, line_pt=0.85,
        rounded=True, adj=round_adj(1.46, 0.64, 3.0),
        pad_lr_cm=0.04, pad_tb_cm=0.02, anchor="ctr", record_box=True, group="fig2_hub",
    )
    sb.add_textbox(
        "Fig2_LblGEN", px(6.24), py(-2.74), 1.15, 0.64,
        [Para([
            Run("a", size=12.8, italic=True, bold=True, color=C_INK, font=FONT_PROSE),
            Run("(0)", size=12.6, bold=True, baseline=30000, color=C_INK, font=FONT_PROSE),
        ], align="l", line_pt=14.8)],
        pad_lr_cm=0.04, pad_tb_cm=0.02, anchor="ctr", record_box=True, group="fig2_hub",
    )
    sb.add_textbox(
        "Fig2_TagREP", px(7.68), py(-2.74), 1.46, 0.64,
        [Para([Run("[REP]", size=12.0, bold=True, color=C_NAVY, font=FONT_PROSE)], align="ctr", line_pt=14.2)],
        fill=mix_hex(C_TEAL, 12), line_color=c_teal_80, line_pt=0.85,
        rounded=True, adj=round_adj(1.46, 0.64, 3.0),
        pad_lr_cm=0.04, pad_tb_cm=0.02, anchor="ctr", record_box=True, group="fig2_hub",
    )
    sb.add_textbox(
        "Fig2_LblREP", px(9.18), py(-2.74), 1.15, 0.64,
        [Para([
            Run("a", size=12.8, italic=True, bold=True, color=C_INK, font=FONT_PROSE),
            Run("(k)", size=12.6, italic=True, bold=True, baseline=30000, color=C_INK, font=FONT_PROSE),
        ], align="l", line_pt=14.8)],
        pad_lr_cm=0.04, pad_tb_cm=0.02, anchor="ctr", record_box=True, group="fig2_hub",
    )

    # 3. Symbolic Executor (White card; unified Navy Bold 14pt title + Ink 12.4pt body)
    ex, ey, ew, eh = cbox(15.40, -2.40, 5.55, 2.12)
    sb.add_textbox(
        "Fig2_Executor", ex, ey, ew, eh,
        [
            Para([Run("Symbolic Executor", size=14.0, bold=True, color=C_NAVY, font=FONT_PROSE)],
                 align="ctr", line_pt=16.2, space_after_pt=2.5),
            Para([
                Run("Exact check: ", size=12.4, color=C_INK, font=FONT_PROSE),
                Run("0.026 ms", size=12.4, bold=True, color=C_INK, font=FONT_PROSE),
            ], align="ctr", line_pt=15.0, space_after_pt=1.5),
            Para([
                Run("First error (", size=12.4, color=C_INK, font=FONT_PROSE),
                Run("t", size=12.4, italic=True, color=C_INK, font=FONT_PROSE),
                Run(", ", size=12.4, color=C_INK, font=FONT_PROSE),
                Run("r", size=12.4, italic=True, color=C_INK, font=FONT_PROSE),
                Run(") & state", size=12.4, color=C_INK, font=FONT_PROSE),
            ], align="ctr", line_pt=15.0),
        ],
        fill=C_WHITE, line_color=c_teal_85, line_pt=1.25,
        rounded=True, adj=round_adj(ew, eh, 5.0),
        pad_lr_cm=0.08, pad_tb_cm=0.06, anchor="ctr", record_box=True, group="fig2_row1",
    )

    # 4. Certified Early Stop Output (Teal emphasis tint highlights valid output; Navy Bold 14pt title + Ink 12.4pt body)
    fx, fy, fw, fh = cbox(22.45, -2.40, 3.55, 1.98)
    sb.add_textbox(
        "Fig2_FinalPlan", fx, fy, fw, fh,
        [
            Para([
                Run("Final Plan ", size=14.0, bold=True, color=C_NAVY, font=FONT_PROSE),
                Run("✓", size=14.0, bold=True, color=c_teal_85, font=FONT_PROSE),
            ], align="ctr", line_pt=16.0, space_after_pt=2.0),
            Para([Run("Early Stop", size=12.4, color=C_INK, font=FONT_PROSE)],
                 align="ctr", line_pt=15.0, space_after_pt=1.0),
            Para([Run("0 Regressions", size=12.4, bold=True, color=C_INK, font=FONT_PROSE)],
                 align="ctr", line_pt=15.0),
        ],
        fill=mix_hex(C_TEAL, 11), line_color=c_teal_85, line_pt=1.3,
        rounded=True, adj=round_adj(fw, fh, 5.0),
        pad_lr_cm=0.06, pad_tb_cm=0.04, anchor="ctr", record_box=True, group="fig2_row1",
    )

    # Horizontal primary flow arrows + labels
    sb.add_line(
        "Fig2_Arr_InpModel", px(3.495), py(-2.40), px(4.375), py(-2.40),
        color=c_navy_90, line_pt=2.0, tail_end=("stealth", "med", "med"),
    )
    sb.add_line(
        "Fig2_Arr_ModelExec", px(10.525), py(-2.40), px(12.625), py(-2.40),
        color=c_navy_90, line_pt=2.0, tail_end=("stealth", "med", "med"),
    )
    sb.add_textbox(
        "Fig2_Lbl_Plan", px(10.55), py(-1.66), 2.05, 0.64,
        [Para([
            Run("Plan ", size=12.8, bold=True, color=C_NAVY, font=FONT_PROSE),
            Run("a", size=12.8, italic=True, bold=True, color=C_NAVY, font=FONT_PROSE),
            Run("(k)", size=12.6, italic=True, bold=True, baseline=30000, color=C_NAVY, font=FONT_PROSE),
        ], align="ctr", line_pt=15.0)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, anchor="ctr", record_box=False,
    )
    sb.add_line(
        "Fig2_Arr_ExecOut", px(18.175), py(-2.40), px(20.675), py(-2.40),
        color=c_teal_90, line_pt=2.0, tail_end=("stealth", "med", "med"),
    )
    sb.add_textbox(
        "Fig2_Lbl_Valid", px(18.20), py(-1.66), 2.45, 0.64,
        [Para([Run("Valid ✓", size=12.8, bold=True, color=c_teal_85, font=FONT_PROSE)], align="ctr", line_pt=15.0)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, anchor="ctr", record_box=False,
    )

    # Vertical arrow Executor -> CPAT Trie Spotlight
    sb.add_line(
        "Fig2_Arr_ExecCPAT", px(15.40), py(-3.46), px(15.40), py(-4.32),
        color=c_teal_90, line_pt=2.0, tail_end=("stealth", "med", "med"),
    )
    sb.add_textbox(
        "Fig2_Lbl_Invalid", px(15.62), py(-3.55), 4.65, 0.66,
        [Para([
            Run("Invalid (", size=12.8, bold=True, color=C_CRIMSON, font=FONT_PROSE),
            Run("t", size=12.8, italic=True, bold=True, color=C_CRIMSON, font=FONT_PROSE),
            Run(", ", size=12.8, bold=True, color=C_CRIMSON, font=FONT_PROSE),
            Run("r", size=12.8, italic=True, bold=True, color=C_CRIMSON, font=FONT_PROSE),
            Run("), ", size=12.8, bold=True, color=C_CRIMSON, font=FONT_PROSE),
            Run("k", size=12.8, italic=True, bold=True, color=C_CRIMSON, font=FONT_PROSE),
            Run(" < 2", size=12.8, bold=True, color=C_CRIMSON, font=FONT_PROSE),
        ], align="l", line_pt=15.0)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, anchor="ctr", record_box=False,
    )

    # 5. CPAT Prefix-Trie Spotlight Container (shifted right to x=10.30 for crisp dual routing)
    sb.add_rect(
        "Fig2_CPATBoxBG", px(10.30), py(-4.32), 13.95, 2.74,
        fill=C_WHITE, line_color=c_teal_85, line_pt=1.4,
        rounded=True, adj=round_adj(13.95, 2.74, 5.0),
    )
    sb.add_textbox(
        "Fig2_CPATTitle", px(10.56), py(-4.40), 13.50, 0.70,
        [Para([Run("CPAT Prefix-Trie Mask (Subword Logit Constraint)",
                   size=13.8, bold=True, color=C_NAVY, font=FONT_PROSE)], align="l", line_pt=16.2)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, anchor="ctr", record_box=True, group="fig2_trie",
    )

    # Miniature Prefix-Trie nodes & annotations (uniform 12.6pt Times New Roman)
    px_b, py_b, pw_b, ph_b = cbox(12.15, -5.98, 2.95, 0.68)
    sb.add_textbox(
        "Fig2_TriePrefix", px_b, py_b, pw_b, ph_b,
        [Para([
            Run("Prefix ", size=12.6, bold=True, color=C_NAVY, font=FONT_PROSE),
            Run("a", size=12.6, italic=True, bold=True, color=C_NAVY, font=FONT_PROSE),
            Run("1:t−1", size=12.2, italic=True, bold=True, baseline=-25000, color=C_NAVY, font=FONT_PROSE),
        ], align="ctr", line_pt=14.8)],
        fill=mix_hex(C_NAVY, 8), line_color=c_navy_80, line_pt=1.1,
        rounded=True, adj=round_adj(pw_b, ph_b, 3.5),
        pad_lr_cm=0.04, pad_tb_cm=0.02, anchor="ctr", record_box=True, group="fig2_trie",
    )

    bx1, by1, bw1, bh1 = cbox(16.45, -5.46, 3.15, 0.66)
    sb.add_textbox(
        "Fig2_TrieBan", bx1, by1, bw1, bh1,
        [Para([
            Run("× ", size=12.6, bold=True, color=C_CRIMSON, font=FONT_PROSE),
            Run("a", size=12.6, italic=True, bold=True, color=C_CRIMSON, font=FONT_PROSE),
            Run("t", size=12.2, italic=True, bold=True, baseline=-25000, color=C_CRIMSON, font=FONT_PROSE),
            Run(" (failed)", size=12.6, bold=True, color=C_CRIMSON, font=FONT_PROSE),
        ], align="ctr", line_pt=14.8)],
        fill=mix_hex(C_CRIMSON, 9), line_color=c_crim_80, line_pt=1.1,
        rounded=True, adj=round_adj(bw1, bh1, 3.5),
        pad_lr_cm=0.04, pad_tb_cm=0.02, anchor="ctr", record_box=True, group="fig2_trie",
    )
    sb.add_textbox(
        "Fig2_TrieBanLbl", px(18.18), py(-5.13), 5.95, 0.66,
        [Para([
            Run("⇒ logit = −∞ (hard ban)", size=12.6, bold=True, color=C_CRIMSON, font=FONT_PROSE),
        ], align="l", line_pt=14.8)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, anchor="ctr", record_box=True, group="fig2_trie",
    )

    bx2, by2, bw2, bh2 = cbox(16.45, -6.52, 3.15, 0.66)
    sb.add_textbox(
        "Fig2_TrieAlt", bx2, by2, bw2, bh2,
        [Para([
            Run("✓ ", size=12.6, bold=True, color=c_teal_85, font=FONT_PROSE),
            Run("a′", size=12.6, italic=True, bold=True, color=C_NAVY, font=FONT_PROSE),
            Run("t", size=12.2, italic=True, bold=True, baseline=-25000, color=C_NAVY, font=FONT_PROSE),
            Run(" (valid)", size=12.6, bold=True, color=C_NAVY, font=FONT_PROSE),
        ], align="ctr", line_pt=14.8)],
        fill=mix_hex(C_TEAL, 10), line_color=c_teal_80, line_pt=1.1,
        rounded=True, adj=round_adj(bw2, bh2, 3.5),
        pad_lr_cm=0.04, pad_tb_cm=0.02, anchor="ctr", record_box=True, group="fig2_trie",
    )
    sb.add_textbox(
        "Fig2_TrieAltLbl", px(18.18), py(-6.19), 5.95, 0.66,
        [Para([
            Run("⇒ branch at step ", size=12.6, bold=True, color=C_INK, font=FONT_PROSE),
            Run("t", size=12.6, italic=True, bold=True, color=C_INK, font=FONT_PROSE),
        ], align="l", line_pt=14.8)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, anchor="ctr", record_box=True, group="fig2_trie",
    )

    # Native 2-bend elbow connectors branching from Prefix -> Ban (dashed) & Valid (solid)
    sb.add_elbow3(
        "Fig2_Arr_TrieBan", px(13.625), py(-5.98), px(14.08), px(14.875), py(-5.46),
        color=C_CRIMSON, line_pt=1.7, dash="dash", tail_end=("stealth", "sm", "med"),
    )
    sb.add_elbow3(
        "Fig2_Arr_TrieAlt", px(13.625), py(-5.98), px(14.08), px(14.875), py(-6.52),
        color=c_teal_90, line_pt=1.9, tail_end=("stealth", "sm", "med"),
    )

    # Native L-shaped feedback loop CPAT -> directly into [REP] (x=8.95)
    sb.add_elbow2(
        "Fig2_Arr_Feedback", px(10.30), py(-5.56), px(8.95), py(-3.625),
        color=c_teal_90, line_pt=2.0, tail_end=("stealth", "med", "med"),
    )
    sb.add_textbox(
        "Fig2_FeedbackLbl", px(5.58), py(-5.74), 4.66, 1.24,
        [
            Para([Run("Error state + Trie mask", size=11.6, bold=True, color=C_NAVY, font=FONT_PROSE)],
                 align="ctr", line_pt=14.0, space_after_pt=1.5),
            Para([
                Run("accumulated, ", size=11.6, color=C_SLATE, font=FONT_PROSE),
                Run("k", size=11.6, italic=True, color=C_SLATE, font=FONT_PROSE),
                Run(" ≤ 2", size=11.6, color=C_SLATE, font=FONT_PROSE),
            ], align="ctr", line_pt=14.0),
        ],
        pad_lr_cm=0.02, pad_tb_cm=0.02, anchor="ctr", record_box=False,
    )

    # ================= LOWER CONTAINER: ISOLATED PARALLEL CONTROL ARM S =================
    sb.add_rect(
        "Fig2_ControlBG", px(0.00), py(-7.92), 24.60, 2.20,
        fill=mix_hex(C_AMBER, 5), line_color=c_amber_85, line_pt=1.5, dash="dash",
        rounded=True, adj=round_adj(24.60, 2.20, 6.0),
    )

    # EXPLICIT PARALLEL FORK ARROW: Shared Init a^(0) branches straight from [GEN] (x=5.45) into Arm S
    sb.add_line(
        "Fig2_Arr_ParallelFork", px(5.45), py(-3.625), px(5.45), py(-8.27),
        color=c_amber_90, line_pt=1.8, dash="dash", tail_end=("stealth", "med", "med"),
    )
    sb.add_textbox(
        "Fig2_ForkLbl", px(0.32), py(-5.05), 4.92, 1.22,
        [
            Para([Run("Parallel Fork · RQ2", size=11.6, bold=True, color=C_NAVY, font=FONT_PROSE)],
                 align="r", line_pt=14.0, space_after_pt=1.5),
            Para([
                Run("Shared init ", size=11.6, color=C_SLATE, font=FONT_PROSE),
                Run("a", size=11.6, italic=True, color=C_SLATE, font=FONT_PROSE),
                Run("(0)", size=11.4, baseline=30000, color=C_SLATE, font=FONT_PROSE),
                Run(" only", size=11.6, color=C_SLATE, font=FONT_PROSE),
            ], align="r", line_pt=14.0),
        ],
        pad_lr_cm=0.02, pad_tb_cm=0.02, anchor="ctr", record_box=False,
    )

    # Isolation boundary label cleanly centered right of the downward fork arrow
    sb.add_textbox(
        "Fig2_IsolationBoundary", px(6.10), py(-7.34), 18.00, 0.56,
        [Para([
            Run("— Strict Isolation Boundary: Zero Online Executor Calls in Arm S —",
                size=11.6, bold=True, color=C_SLATE, font=FONT_PROSE),
        ], align="ctr", line_pt=13.4)],
        fill=None, pad_lr_cm=0.04, pad_tb_cm=0.01, anchor="ctr", record_box=False,
    )

    # Left badge for Control Arm S (uniform Navy heading + Ink subtitle, no parentheses)
    sb.add_textbox(
        "Fig2_ControlPill", px(0.38), py(-8.26), 3.68, 0.72,
        [Para([Run("Control Arm S", size=13.2, bold=True, color=C_NAVY, font=FONT_PROSE)],
              align="ctr", line_pt=15.4)],
        fill=mix_hex(C_AMBER, 14), line_color=c_amber_85, line_pt=1.0,
        rounded=True, adj=round_adj(3.68, 0.72, 4.5),
        pad_lr_cm=0.06, pad_tb_cm=0.04, anchor="ctr", record_box=True, group="fig2_ctrl_s",
    )
    sb.add_textbox(
        "Fig2_ControlSub", px(0.14), py(-9.12), 4.16, 0.64,
        [Para([Run("0 Online Executor", size=12.4, bold=True, color=C_INK, font=FONT_PROSE)],
              align="ctr", line_pt=14.6)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, anchor="ctr", record_box=True, group="fig2_ctrl_s",
    )

    # 3 uniform white Control Arm S cards: ALL Navy Bold 13.2pt titles + Ink 12.4pt body
    sx1, sy1, sw1, sh1 = cbox(7.45, -9.02, 5.65, 1.50)
    sb.add_textbox(
        "Fig2_SVer", sx1, sy1, sw1, sh1,
        [
            Para([Run("[VER-COT] Self-Verify", size=13.2, bold=True, color=C_NAVY, font=FONT_PROSE)],
                 align="ctr", line_pt=15.4, space_after_pt=2.5),
            Para([Run("Same model traces coords", size=12.4, color=C_INK, font=FONT_PROSE)],
                 align="ctr", line_pt=14.8),
        ],
        fill=C_WHITE, line_color=c_amber_85, line_pt=1.25,
        rounded=True, adj=round_adj(sw1, sh1, 5.0),
        pad_lr_cm=0.06, pad_tb_cm=0.04, anchor="ctr", record_box=True, group="fig2_ctrl_s",
    )

    sx2, sy2, sw2, sh2 = cbox(14.32, -9.02, 5.45, 1.50)
    sb.add_textbox(
        "Fig2_SSoft", sx2, sy2, sw2, sh2,
        [
            Para([Run("Soft Tabu Penalty", size=13.2, bold=True, color=C_NAVY, font=FONT_PROSE)],
                 align="ctr", line_pt=15.4, space_after_pt=2.5),
            Para([
                Run("No hard bans; finite −", size=12.4, color=C_INK, font=FONT_PROSE),
                Run("λw", size=12.4, italic=True, color=C_INK, font=FONT_PROSE),
            ], align="ctr", line_pt=14.8),
        ],
        fill=C_WHITE, line_color=c_amber_85, line_pt=1.25,
        rounded=True, adj=round_adj(sw2, sh2, 5.0),
        pad_lr_cm=0.06, pad_tb_cm=0.04, anchor="ctr", record_box=True, group="fig2_ctrl_s",
    )

    sx3, sy3, sw3, sh3 = cbox(21.25, -9.02, 5.65, 1.50)
    sb.add_textbox(
        "Fig2_SRep", sx3, sy3, sw3, sh3,
        [
            Para([
                Run("[REP] Self-Repair (", size=13.2, bold=True, color=C_NAVY, font=FONT_PROSE),
                Run("k", size=13.2, italic=True, bold=True, color=C_NAVY, font=FONT_PROSE),
                Run(" ≤ 2)", size=13.2, bold=True, color=C_NAVY, font=FONT_PROSE),
            ], align="ctr", line_pt=15.4, space_after_pt=2.5),
            Para([Run("Self-diagnosis only", size=12.4, color=C_INK, font=FONT_PROSE)],
                 align="ctr", line_pt=14.8),
        ],
        fill=C_WHITE, line_color=c_amber_85, line_pt=1.25,
        rounded=True, adj=round_adj(sw3, sh3, 5.0),
        pad_lr_cm=0.06, pad_tb_cm=0.04, anchor="ctr", record_box=True, group="fig2_ctrl_s",
    )

    sb.add_line(
        "Fig2_Arr_S1", px(10.275), py(-9.02), px(11.595), py(-9.02),
        color=c_amber_90, line_pt=1.8, dash="dash", tail_end=("stealth", "med", "med"),
    )
    sb.add_line(
        "Fig2_Arr_S2", px(17.045), py(-9.02), px(18.425), py(-9.02),
        color=c_amber_90, line_pt=1.8, dash="dash", tail_end=("stealth", "med", "med"),
    )

    return y + fig_h + 0.10


# ============================================================================
# Poster Content Sections (Two-Pass Measurable Renderers for Exact \vfill)
# ============================================================================

def render_sec1(sb: SlideBuilder, x: float, y: float, w: float, grp: str, figs: dict[str, CompiledGraphic]) -> float:
    y = sb.add_section_header("1", "Introduction & Protocol", x, y, w, group=grp)
    y = render_fig1_native(sb, x, y, w, grp)
    y += 0.12
    y = sb.add_flow_textbox(
        "Fig1Caption", x, y, w,
        [Para([
            Run("Figure 1. ", size=15.5, bold=True, color=C_SLATE),
            Run("Grounded 6×6 Grid Path Planning Task.", size=15.5, color=C_SLATE),
        ], line_pt=19.6)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, extra_cushion_cm=0.14, group=grp,
    )
    y += 0.16
    paras = [
        Para([
            Run("Under ≤ 250M params and ≤ 4k examples, small LMs memorize ", size=20.0, color=C_INK),
            Run("Row-First", size=20.0, italic=True, color=C_INK),
            Run(" shortcuts, repeat failed plans verbatim, and miss obstacle collisions in self-verification.", size=20.0, color=C_INK),
        ], bullet=True, space_after_pt=5.0, line_pt=24.8),
        Para([
            Run("Grids are split by layout hash with ", size=20.0, color=C_INK),
            Run("zero overlap", size=20.0, bold=True, color=C_INK),
            Run(" across train, dev, ID, and OOD, alongside a sealed ", size=20.0, color=C_INK),
            Run("Dense", size=20.0, bold=True, color=C_INK),
            Run(" test set unlocked only once at final evaluation.", size=20.0, color=C_INK),
        ], bullet=True, space_after_pt=5.0, line_pt=24.8),
        Para([
            Run("We examine three questions: ", size=20.0, color=C_INK),
            Run("RQ1", size=20.0, bold=True, color=C_INK),
            Run(", whether closed-loop repair can escape greedy repetition; ", size=20.0, color=C_INK),
            Run("RQ2", size=20.0, bold=True, color=C_INK),
            Run(", how symbolic Arm E compares to isolated self-verification Arm S; and ", size=20.0, color=C_INK),
            Run("RQ3", size=20.0, bold=True, color=C_INK),
            Run(", whether single-error training transfers to multi-error OOD and dense grids.", size=20.0, color=C_INK),
        ], bullet=True, space_after_pt=0.0, line_pt=24.8),
    ]
    return sb.add_flow_textbox("Sec1Bullets", x, y, w, paras, pad_lr_cm=0.04, pad_tb_cm=0.04, extra_cushion_cm=0.16, group=grp)


def render_sec2(sb: SlideBuilder, x: float, y: float, w: float, grp: str, figs: dict[str, CompiledGraphic]) -> float:
    y = sb.add_section_header("2", "Methodology & Theory", x, y, w, group=grp)
    y = render_fig2_native(sb, x, y, w, grp)
    y += 0.12
    y = sb.add_flow_textbox(
        "Fig2Caption", x, y, w,
        [Para([
            Run("Figure 2. ", size=15.5, bold=True, color=C_SLATE),
            Run("Unified GVR & CPAT Closed-Loop Architecture.", size=15.5, color=C_SLATE),
        ], line_pt=19.6)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, extra_cushion_cm=0.14, group=grp,
    )
    y += 0.18

    # Dynamically measure 4-item Theory Card internal blocks before drawing background card behind them
    inner_x = x + 0.44
    inner_w = w - 0.78
    p0 = [Para([
        Run("1. Unified Multitask Backbone. ", size=16.0, bold=True, color=C_NAVY),
        Run("One Flan-T5-base unifies generation ", size=16.0, color=C_INK),
        Run("[GEN]", size=16.0, bold=True, color=C_INK),
        Run(", coordinate verification ", size=16.0, color=C_INK),
        Run("[VER-COT]", size=16.0, bold=True, color=C_INK),
        Run(", and repair ", size=16.0, color=C_INK),
        Run("[REP]", size=16.0, bold=True, color=C_INK),
        Run(" with synced coordinate dropout.", size=16.0, color=C_INK),
    ], line_pt=20.4)]
    p1 = [Para([
        Run("2. Sample-Balanced Loss. ", size=16.0, bold=True, color=C_NAVY),
        Run("Loss is normalized per example so long traces never drown out short plans:", size=16.0, color=C_INK),
    ], line_pt=20.4)]
    p2 = [Para([
        Run("3. CPAT Tabu Edge. ", size=16.0, bold=True, color=C_NAVY),
        Run("Each first error ", size=16.0, color=C_INK),
        Run("d", size=16.0, italic=True, color=C_INK),
        Run(" = (", size=16.0, color=C_INK),
        Run("t", size=16.0, italic=True, color=C_INK),
        Run(", ", size=16.0, color=C_INK),
        Run("r", size=16.0, italic=True, color=C_INK),
        Run(") becomes a hard trie ban (", size=16.0, color=C_INK),
        Run("K", size=16.0, italic=True, color=C_INK),
        Run(" ≤ 2) that branches at step ", size=16.0, color=C_INK),
        Run("t", size=16.0, italic=True, color=C_INK),
        Run(":", size=16.0, color=C_INK),
    ], line_pt=20.4)]
    p3 = [Para([
        Run("4. Zero-Regression Monotonicity. ", size=16.0, bold=True, color=C_NAVY),
        Run("Early stopping and candidate ranking (Valid > Feasible > closest to ", size=16.0, color=C_INK),
        Run("g", size=16.0, italic=True, color=C_INK),
        Run(") guarantee ", size=16.0, color=C_INK),
        Run("S", size=16.0, italic=True, color=C_INK),
        Run("0", size=16.0, baseline=-25000, color=C_INK),
        Run(" ⊆ ", size=16.0, color=C_INK),
        Run("S", size=16.0, italic=True, color=C_INK),
        Run("1", size=16.0, baseline=-25000, color=C_INK),
        Run(" ⊆ ", size=16.0, color=C_INK),
        Run("S", size=16.0, italic=True, color=C_INK),
        Run("2", size=16.0, baseline=-25000, color=C_INK),
        Run(" with ", size=16.0, color=C_INK),
        Run("zero regressions", size=16.0, bold=True, color=C_INK),
        Run(".", size=16.0, color=C_INK),
    ], line_pt=20.4)]

    h0, _ = measure_textbox_height(p0, inner_w, pad_lr_cm=0.02, pad_tb_cm=0.02, extra_cushion_cm=0.10)
    h1, _ = measure_textbox_height(p1, inner_w, pad_lr_cm=0.02, pad_tb_cm=0.02, extra_cushion_cm=0.10)
    h2, _ = measure_textbox_height(p2, inner_w, pad_lr_cm=0.02, pad_tb_cm=0.02, extra_cushion_cm=0.10)
    h3, _ = measure_textbox_height(p3, inner_w, pad_lr_cm=0.02, pad_tb_cm=0.02, extra_cushion_cm=0.12)
    _, eq1_h = fit_graphic_size(figs["eq1"], inner_w, 2.25, allow_upscale=False)
    _, eq2_h = fit_graphic_size(figs["eq2"], inner_w, 2.45, allow_upscale=False)

    pad_top = 0.22
    pad_bot = 0.20
    gap_eq = 0.12
    gap_blk = 0.16
    tc_h = pad_top + h0 + gap_blk + h1 + gap_eq + eq1_h + gap_blk + h2 + gap_eq + eq2_h + gap_blk + h3 + pad_bot

    sb.add_accent_card_bg(
        "TheoryCardBG", x, y, w, tc_h,
        fill=C_SOFTBG, border_color=C_NAVY_BORDER, bar_color=C_NAVY,
        bar_w=0.15, adj=2000, record_box=True, group=grp,
    )

    cy = y + pad_top
    cy = sb.add_textbox("TheoryPart0", inner_x, cy, inner_w, h0, p0, pad_lr_cm=0.02, pad_tb_cm=0.02, record_box=True, group="theory_inner")
    cy += gap_blk
    cy = sb.add_textbox("TheoryPart1", inner_x, cy, inner_w, h1, p1, pad_lr_cm=0.02, pad_tb_cm=0.02, record_box=True, group="theory_inner")
    cy += gap_eq
    _, _, cy = sb.add_graphic("Eq1_SampleMean", figs["eq1"], inner_x, cy, inner_w, 2.25, record_box=True, group="theory_inner")
    cy += gap_blk
    cy = sb.add_textbox("TheoryPart2", inner_x, cy, inner_w, h2, p2, pad_lr_cm=0.02, pad_tb_cm=0.02, record_box=True, group="theory_inner")
    cy += gap_eq
    _, _, cy = sb.add_graphic("Eq2_CPAT", figs["eq2"], inner_x, cy, inner_w, 2.45, record_box=True, group="theory_inner")
    cy += gap_blk
    sb.add_textbox("TheoryPart3", inner_x, cy, inner_w, h3, p3, pad_lr_cm=0.02, pad_tb_cm=0.02, record_box=True, group="theory_inner")

    return y + tc_h


def render_sec3(sb: SlideBuilder, x: float, y: float, w: float, grp: str, figs: dict[str, CompiledGraphic]) -> float:
    y = sb.add_section_header("3", "Experiments: Main Results", x, y, w, group=grp)
    _, _, y = sb.add_graphic("Fig3_MainResults", figs["fig2"], x, y, w, 7.20, group=grp)
    y += 0.12
    y = sb.add_flow_textbox(
        "Fig3Caption", x, y, w,
        [Para([
            Run("Figure 3. ", size=15.5, bold=True, color=C_SLATE),
            Run("End-to-End Success Rate Across Test Splits.", size=15.5, color=C_SLATE),
        ], line_pt=19.6)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, extra_cushion_cm=0.14, group=grp,
    )
    y += 0.16

    # Native Editable Table 1 (Times New Roman, full merged-cell bottom borders across all 9 cols)
    t1_cols = [3.85, 2.30, 2.40, 2.40, 2.55, 2.55, 2.95, 2.95, 2.95]  # sum = 24.90 cm
    t1_row_hs = [0.78, 0.76, 0.76, 0.76, 0.76, 0.76, 0.76, 0.78]      # sum = 6.12 cm
    t1_rows = [
        [
            {"text": "", "align": "l", "bold": True, "size": 14.2, "top_rule": (1.4, C_NAVY)},
            {"text": "", "align": "l", "bold": True, "size": 14.2, "top_rule": (1.4, C_NAVY)},
            {"text": "Dir. G", "align": "r", "bold": True, "size": 14.2, "color": C_NAVY, "top_rule": (1.4, C_NAVY), "bot_rule": (0.6, C_RULE)},
            {"text": "Verify", "align": "r", "bold": True, "size": 14.2, "color": C_NAVY, "top_rule": (1.4, C_NAVY), "bot_rule": (0.6, C_RULE)},
            {"text": "Ctrl E (70)", "align": "ctr", "bold": True, "size": 14.2, "color": C_NAVY, "gridSpan": 2, "top_rule": (1.4, C_NAVY), "bot_rule": (0.6, C_RULE)},
            {"hMerge": True, "top_rule": (1.4, C_NAVY), "bot_rule": (0.6, C_RULE)},
            {"text": "E2E CPAT (60)", "align": "ctr", "bold": True, "size": 14.2, "color": C_NAVY, "gridSpan": 2, "top_rule": (1.4, C_NAVY), "bot_rule": (0.6, C_RULE)},
            {"hMerge": True, "top_rule": (1.4, C_NAVY), "bot_rule": (0.6, C_RULE)},
            {"text": "Self-Ver", "align": "r", "bold": True, "size": 14.2, "color": C_NAVY, "top_rule": (1.4, C_NAVY), "bot_rule": (0.6, C_RULE)},
        ],
        [
            {"text": "Model", "align": "l", "bold": True, "size": 14.2, "color": C_NAVY, "bot_rule": (1.0, C_NAVY)},
            {"text": "Split", "align": "l", "bold": True, "size": 14.2, "color": C_NAVY, "bot_rule": (1.0, C_NAVY)},
            {"text": "SR", "align": "r", "size": 14.2, "bot_rule": (1.0, C_NAVY)},
            {"text": "F1", "align": "r", "size": 14.2, "bot_rule": (1.0, C_NAVY)},
            {"text": "K=1", "align": "r", "size": 14.2, "bot_rule": (1.0, C_NAVY)},
            {"text": "K=2", "align": "r", "size": 14.2, "bot_rule": (1.0, C_NAVY)},
            {"text": "SR", "align": "r", "size": 14.2, "bot_rule": (1.0, C_NAVY)},
            {"text": "Feas", "align": "r", "size": 14.2, "bot_rule": (1.0, C_NAVY)},
            {"text": "S SR", "align": "r", "size": 14.2, "bot_rule": (1.0, C_NAVY)},
        ],
        [
            {"text": "Primary\n(Std)", "align": "l", "bold": True, "size": 14.2, "color": C_NAVY, "rowSpan": 3, "bg": C_TEAL_ROW, "bot_rule": (0.7, C_RULE)},
            {"text": "ID", "align": "l", "size": 14.2, "bg": C_TEAL_ROW},
            {"text": "63.3", "align": "r", "size": 14.2, "bg": C_TEAL_ROW},
            {"text": "72.5", "align": "r", "size": 14.2, "bg": C_TEAL_ROW},
            {"text": "64.3", "align": "r", "bold": True, "size": 14.2, "bg": C_TEAL_ROW},
            {"text": "80.0", "align": "r", "bold": True, "size": 14.2, "bg": C_TEAL_ROW},
            {"text": "76.7", "align": "r", "bold": True, "size": 14.2, "color": C_TEAL_DARK, "bg": C_TEAL_ROW},
            {"text": "96.7", "align": "r", "bold": True, "size": 14.2, "bg": C_TEAL_ROW},
            {"text": "65.0", "align": "r", "size": 14.2, "bg": C_TEAL_ROW},
        ],
        [
            {"vMerge": True, "bg": C_TEAL_ROW},
            {"text": "OOD", "align": "l", "size": 14.2, "bg": C_TEAL_ROW},
            {"text": "61.7", "align": "r", "bold": True, "size": 14.2, "bg": C_TEAL_ROW},
            {"text": "76.2", "align": "r", "size": 14.2, "bg": C_TEAL_ROW},
            {"text": "47.1", "align": "r", "bold": True, "size": 14.2, "bg": C_TEAL_ROW},
            {"text": "68.6", "align": "r", "bold": True, "size": 14.2, "bg": C_TEAL_ROW},
            {"text": "75.0", "align": "r", "size": 14.2, "bg": C_TEAL_ROW},
            {"text": "96.7", "align": "r", "size": 14.2, "bg": C_TEAL_ROW},
            {"text": "63.3", "align": "r", "bold": True, "size": 14.2, "bg": C_TEAL_ROW},
        ],
        [
            {"vMerge": True, "bg": C_TEAL_ROW, "bot_rule": (0.7, C_RULE)},
            {"text": "Dense", "align": "l", "size": 14.2, "bg": C_TEAL_ROW, "bot_rule": (0.7, C_RULE)},
            {"text": "48.3", "align": "r", "bold": True, "size": 14.2, "bg": C_TEAL_ROW, "bot_rule": (0.7, C_RULE)},
            {"text": "73.8", "align": "r", "size": 14.2, "bg": C_TEAL_ROW, "bot_rule": (0.7, C_RULE)},
            {"text": "68.6", "align": "r", "bold": True, "size": 14.2, "bg": C_TEAL_ROW, "bot_rule": (0.7, C_RULE)},
            {"text": "74.3", "align": "r", "size": 14.2, "bg": C_TEAL_ROW, "bot_rule": (0.7, C_RULE)},
            {"text": "63.3", "align": "r", "size": 14.2, "bg": C_TEAL_ROW, "bot_rule": (0.7, C_RULE)},
            {"text": "88.3", "align": "r", "size": 14.2, "bg": C_TEAL_ROW, "bot_rule": (0.7, C_RULE)},
            {"text": "48.3", "align": "r", "bold": True, "size": 14.2, "bg": C_TEAL_ROW, "bot_rule": (0.7, C_RULE)},
        ],
        [
            {"text": "Aug-4k\n(De-Short.)", "align": "l", "bold": True, "size": 14.2, "color": C_NAVY, "rowSpan": 3, "bot_rule": (1.4, C_NAVY)},
            {"text": "ID", "align": "l", "size": 14.2},
            {"text": "70.0", "align": "r", "bold": True, "size": 14.2},
            {"text": "74.2", "align": "r", "size": 14.2},
            {"text": "54.3", "align": "r", "size": 14.2},
            {"text": "70.0", "align": "r", "size": 14.2},
            {"text": "75.0", "align": "r", "size": 14.2},
            {"text": "95.0", "align": "r", "size": 14.2},
            {"text": "68.3", "align": "r", "bold": True, "size": 14.2},
        ],
        [
            {"vMerge": True},
            {"text": "OOD", "align": "l", "size": 14.2},
            {"text": "55.0", "align": "r", "size": 14.2},
            {"text": "76.4", "align": "r", "size": 14.2},
            {"text": "38.6", "align": "r", "size": 14.2},
            {"text": "65.7", "align": "r", "size": 14.2},
            {"text": "80.0", "align": "r", "bold": True, "size": 14.2},
            {"text": "98.3", "align": "r", "bold": True, "size": 14.2},
            {"text": "55.0", "align": "r", "size": 14.2},
        ],
        [
            {"vMerge": True, "bot_rule": (1.4, C_NAVY)},
            {"text": "Dense", "align": "l", "size": 14.2, "bot_rule": (1.4, C_NAVY)},
            {"text": "40.0", "align": "r", "size": 14.2, "bot_rule": (1.4, C_NAVY)},
            {"text": "75.3", "align": "r", "size": 14.2, "bot_rule": (1.4, C_NAVY)},
            {"text": "60.0", "align": "r", "size": 14.2, "bot_rule": (1.4, C_NAVY)},
            {"text": "78.6", "align": "r", "bold": True, "size": 14.2, "bot_rule": (1.4, C_NAVY)},
            {"text": "71.7", "align": "r", "bold": True, "size": 14.2, "bot_rule": (1.4, C_NAVY)},
            {"text": "93.3", "align": "r", "bold": True, "size": 14.2, "bot_rule": (1.4, C_NAVY)},
            {"text": "40.0", "align": "r", "size": 14.2, "bot_rule": (1.4, C_NAVY)},
        ],
    ]
    y = sb.add_table("Table1_MainMetrics", x, y, t1_cols, t1_row_hs, t1_rows, group=grp, font=FONT_PROSE)
    y += 0.16
    y = sb.add_flow_textbox(
        "Table1Caption", x, y, w,
        [Para([
            Run("Table 1. ", size=15.5, bold=True, color=C_SLATE),
            Run("Main Test Performance Comparison (%).", size=15.5, color=C_SLATE),
        ], line_pt=19.6)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, extra_cushion_cm=0.12, group=grp,
    )
    y += 0.16
    y = sb.add_flow_textbox(
        "Sec3Bullets", x, y, w,
        [
            Para([
                Run("Multitask sharing overcomes isolated-baseline collapse with ", size=20.0, color=C_INK),
                Run("100% BFS-optimal", size=20.0, bold=True, color=C_INK),
                Run(" plans, while multi-round CPAT rescues multi-error OOD failures with ", size=20.0, color=C_INK),
                Run("zero regressions", size=20.0, bold=True, color=C_INK),
                Run(".", size=20.0, color=C_INK),
            ], bullet=True, space_after_pt=4.5, line_pt=24.8),
            Para([
                Run("De-shortcutting trades a modest drop in direct ID generation for stronger OOD and Dense generalization; high feasibility shows that CPAT eliminates nearly all safety faults, leaving ", size=20.0, color=C_INK),
                Run("single-step goal gaps", size=20.0, bold=True, color=C_INK),
                Run(" as the main residual frontier.", size=20.0, color=C_INK),
            ], bullet=True, space_after_pt=0.0, line_pt=24.8),
        ],
        pad_lr_cm=0.04, pad_tb_cm=0.04, extra_cushion_cm=0.14, group=grp,
    )
    return y


def render_sec4(sb: SlideBuilder, x: float, y: float, w: float, grp: str, figs: dict[str, CompiledGraphic]) -> float:
    y = sb.add_section_header("4", "Ablation & Efficiency", x, y, w, group=grp)
    _, _, y = sb.add_graphic("Fig4_Ablation", figs["fig3"], x, y, w, 8.60, group=grp)
    y += 0.14
    y = sb.add_flow_textbox(
        "Fig4Caption", x, y, w,
        [Para([
            Run("Figure 4. ", size=15.5, bold=True, color=C_SLATE),
            Run("Frozen Primary weights across decoding arms: (a) syntax grammar (+0 pp) & whole-path ban stall near greedy while CPAT jumps +11.7–13.3 pp; (b) repetition drops 72/76 → 0/76.", size=15.5, color=C_SLATE),
        ], line_pt=19.6)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, extra_cushion_cm=0.14, group=grp,
    )
    y += 0.18
    y = sb.add_flow_textbox(
        "Sec4Bullets", x, y, w,
        [
            Para([
                Run("Prefix Tabu Beats Syntax: ", size=20.0, bold=True, color=C_INK),
                Run("Grammar alone cannot escape mode-collapsed repair; banning the failed prefix edge forces branching at step ", size=20.0, color=C_INK),
                Run("t", size=20.0, italic=True, color=C_INK),
                Run(".", size=20.0, color=C_INK),
            ], bullet=True, space_after_pt=5.0, line_pt=24.8),
            Para([
                Run("Controlled Repair Leap: ", size=20.0, bold=True, color=C_INK),
                Run("On identical weights, CPAT lifts ", size=20.0, color=C_INK),
                Run("K", size=20.0, italic=True, color=C_INK),
                Run("=2 repair by ", size=20.0, color=C_INK),
                Run("+21.4 pp", size=20.0, bold=True, color=C_TEAL_DARK),
                Run(" (ID) and ", size=20.0, color=C_INK),
                Run("+18.6 pp", size=20.0, bold=True, color=C_TEAL_DARK),
                Run(" (Dense).", size=20.0, color=C_INK),
            ], bullet=True, space_after_pt=0.0, line_pt=24.8),
        ],
        pad_lr_cm=0.04, pad_tb_cm=0.04, extra_cushion_cm=0.16, group=grp,
    )
    y += 0.24
    _, _, y = sb.add_graphic("Fig5_Pareto", figs["fig4"], x, y, w, 8.00, group=grp)
    y += 0.14
    y = sb.add_flow_textbox(
        "Fig5Caption", x, y, w,
        [Para([
            Run("Figure 5. ", size=15.5, bold=True, color=C_SLATE),
            Run("Quality–Latency frontier: Primary CPAT adds +4.5 ms/ex for +12.8 pp mean SR (2.81× faster than Self-Verify; ", size=15.5, color=C_SLATE),
            Run("7.15/20 GPU-h", size=15.5, bold=True, color=C_SLATE),
            Run(", ", size=15.5, color=C_SLATE),
            Run("4.80 GB", size=15.5, bold=True, color=C_SLATE),
            Run(" peak VRAM, ", size=15.5, color=C_SLATE),
            Run("0.026 ms", size=15.5, bold=True, color=C_SLATE),
            Run("/check).", size=15.5, color=C_SLATE),
        ], line_pt=19.6)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, extra_cushion_cm=0.14, group=grp,
    )
    return y


def render_sec5(sb: SlideBuilder, x: float, y: float, w: float, grp: str, figs: dict[str, CompiledGraphic]) -> float:
    y = sb.add_section_header("5", "Error Analysis & Case Studies", x, y, w, group=grp)
    row_y = y

    fig5_max_w = 12.2
    fig5_w, fig5_h = fit_graphic_size(figs["fig5"], fig5_max_w, 8.20, allow_upscale=False)
    card_x = x + 12.7
    card_w = w - 12.7  # 12.2 cm

    c1_paras = [
        Para([Run("De-Shortcutting Trade-Off:", size=15.8, bold=True, color=C_TEAL_DARK)], line_pt=19.6, space_after_pt=2.5),
        Para([
            Run("Aug-4k + CPAT lifts Dense reorder rescues ", size=15.6, color=C_INK),
            Run("1/25 → 20/25", size=15.6, bold=True, color=C_INK),
            Run(" (total 38→43/60), trading off RF-Valid (29→23).", size=15.6, color=C_INK),
        ], line_pt=19.8),
    ]
    c2_paras = [
        Para([Run("Collision Blind Spot (0/9):", size=15.8, bold=True, color=C_CRIMSON)], line_pt=19.6, space_after_pt=2.5),
        Para([
            Run("ST-CoT localizes illegal (8–9/9) & OOB (5–9/9), yet scores ", size=15.6, color=C_INK),
            Run("0/9", size=15.6, bold=True, color=C_INK),
            Run(" on collisions—whereas CPAT fixes ", size=15.6, color=C_INK),
            Run("15/18, 9/18, 13/18", size=15.6, bold=True, color=C_INK),
            Run(".", size=15.6, color=C_INK),
        ], line_pt=19.8),
    ]

    # Measure inner card text widths (leave 0.38 cm left for accent bar + 0.24 cm right)
    c1_text_w = card_w - 0.62
    c2_text_w = card_w - 0.62
    c1_h, _ = measure_textbox_height(c1_paras, c1_text_w, pad_lr_cm=0.04, pad_tb_cm=0.18, extra_cushion_cm=0.16)
    c2_h, _ = measure_textbox_height(c2_paras, c2_text_w, pad_lr_cm=0.04, pad_tb_cm=0.18, extra_cushion_cm=0.16)
    cards_gap = 0.24
    cards_total_h = c1_h + cards_gap + c2_h
    row_h = max(fig5_h, cards_total_h)

    # Vertically center whichever side is shorter (matching LaTeX minipage[c])
    fig5_y = row_y + (row_h - fig5_h) / 2.0
    cards_y = row_y + (row_h - cards_total_h) / 2.0

    sb.add_graphic("Fig6_DenseStrata", figs["fig5"], x, fig5_y, fig5_max_w, 8.20, center_x=True, group=grp)

    sb.add_accent_card_bg(
        "Card_DeShortcutBG", card_x, cards_y, card_w, c1_h,
        fill=C_SOFTBG, border_color=C_TEAL_BORDER, bar_color=C_TEAL,
        bar_w=0.14, adj=3200, record_box=True, group=grp,
    )
    sb.add_textbox(
        "Card_DeShortcutText", card_x + 0.38, cards_y, c1_text_w, c1_h, c1_paras,
        pad_lr_cm=0.04, pad_tb_cm=0.18, anchor="t", record_box=False,
    )

    c2_y = cards_y + c1_h + cards_gap
    sb.add_accent_card_bg(
        "Card_CollisionBG", card_x, c2_y, card_w, c2_h,
        fill=C_CRIMSON_BG, border_color=C_CRIMSON_BORDER, bar_color=C_CRIMSON,
        bar_w=0.14, adj=3200, record_box=True, group=grp,
    )
    sb.add_textbox(
        "Card_CollisionText", card_x + 0.38, c2_y, c2_text_w, c2_h, c2_paras,
        pad_lr_cm=0.04, pad_tb_cm=0.18, anchor="t", record_box=False,
    )

    y = row_y + row_h + 0.16
    y = sb.add_flow_textbox(
        "Fig6Caption", x, y, w,
        [Para([
            Run("Figure 6. ", size=15.5, bold=True, color=C_SLATE),
            Run("Dense Row-First strata (", size=15.5, color=C_SLATE),
            Run("N", size=15.5, italic=True, color=C_SLATE),
            Run("=60): de-shortcutting + CPAT rescue reorders; ST-CoT misses collisions.", size=15.5, color=C_SLATE),
        ], line_pt=19.6)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, extra_cushion_cm=0.14, group=grp,
    )
    y += 0.22
    _, _, y = sb.add_graphic("Fig7_CaseStudies", figs["fig6"], x, y, w, 12.10, group=grp)
    y += 0.14
    y = sb.add_flow_textbox(
        "Fig7Caption", x, y, w,
        [Para([
            Run("Figure 7. ", size=15.5, bold=True, color=C_SLATE),
            Run("Step 5 test traces (0-based [", size=15.5, color=C_SLATE),
            Run("r", size=15.5, italic=True, color=C_SLATE),
            Run(",", size=15.5, color=C_SLATE),
            Run("c", size=15.5, italic=True, color=C_SLATE),
            Run("]). (a) Accumulated CPAT bans find a 6-step optimal detour; (b) ST-CoT prints obstacle hit ", size=15.5, color=C_SLATE),
            Run("2:3,4", size=15.5, bold=True, color=C_SLATE),
            Run(" yet misses the collision.", size=15.5, color=C_SLATE),
        ], line_pt=19.6)],
        pad_lr_cm=0.02, pad_tb_cm=0.02, extra_cushion_cm=0.14, group=grp,
    )
    return y


def render_sec6(sb: SlideBuilder, x: float, y: float, w: float, grp: str) -> float:
    y = sb.add_section_header("6", "Conclusion & References", x, y, w, group=grp)
    y = sb.add_flow_textbox(
        "Sec6Takeaways", x, y, w,
        [
            Para([
                Run("Closed-Loop Leap: ", size=20.0, bold=True, color=C_INK),
                Run("One unified 248M Flan-T5-base + CPAT rises from 0% (M0) to ", size=20.0, color=C_INK),
                Run("76.7 / 75.0 / 63.3%", size=20.0, bold=True, color=C_INK),
                Run(" E2E SR (0 regressions).", size=20.0, color=C_INK),
            ], bullet=True, space_after_pt=5.5, line_pt=24.8),
            Para([
                Run("Prefix Tabu Over Syntax: ", size=20.0, bold=True, color=C_INK),
                Run("Banning the failed prefix edge cuts repetition ", size=20.0, color=C_INK),
                Run("72/76 → 0/76", size=20.0, bold=True, color=C_INK),
                Run(" at +4.5 ms/ex, where grammar fails (+0 pp).", size=20.0, color=C_INK),
            ], bullet=True, space_after_pt=5.5, line_pt=24.8),
            Para([
                Run("Neuro-Symbolic Boundary: ", size=20.0, bold=True, color=C_INK),
                Run("Neural self-verification stalls on obstacle lookup (", size=20.0, color=C_INK),
                Run("0/9", size=20.0, bold=True, color=C_INK),
                Run("), making 0.026 ms symbolic checks decisive.", size=20.0, color=C_INK),
            ], bullet=True, space_after_pt=0.0, line_pt=24.8),
        ],
        pad_lr_cm=0.04, pad_tb_cm=0.04, extra_cushion_cm=0.16, group=grp,
    )
    y += 0.16
    sb.add_rect("RefDivider", x, y, w, 0.04, fill=C_RULE, record_box=True, group=grp)
    y += 0.16
    y = sb.add_flow_textbox(
        "ReferencesFooter", x, y, w,
        [
            Para([
                Run("References: ", size=14.5, bold=True, color=C_SLATE),
                Run("[1]", size=14.5, bold=True, color=C_SLATE),
                Run(" Aghzal et al., ", size=14.5, color=C_SLATE),
                Run("PPNL", size=14.5, italic=True, color=C_SLATE),
                Run(", ICLR-W 2024.  ", size=14.5, color=C_SLATE),
                Run("[2]", size=14.5, bold=True, color=C_SLATE),
                Run(" Kambhampati et al., ", size=14.5, color=C_SLATE),
                Run("LLM-Modulo", size=14.5, italic=True, color=C_SLATE),
                Run(", ICML 2024.  ", size=14.5, color=C_SLATE),
                Run("[3]", size=14.5, bold=True, color=C_SLATE),
                Run(" Huang et al., ", size=14.5, color=C_SLATE),
                Run("LLMs Cannot Self-Correct", size=14.5, italic=True, color=C_SLATE),
                Run(", ICLR 2024.  ", size=14.5, color=C_SLATE),
                Run("[4]", size=14.5, bold=True, color=C_SLATE),
                Run(" Chung et al., ", size=14.5, color=C_SLATE),
                Run("Flan-T5", size=14.5, italic=True, color=C_SLATE),
                Run(", JMLR 2024.  ", size=14.5, color=C_SLATE),
                Run("[5]", size=14.5, bold=True, color=C_SLATE),
                Run(" Willard & Louf, ", size=14.5, color=C_SLATE),
                Run("Guided Generation", size=14.5, italic=True, color=C_SLATE),
                Run(", 2023.", size=14.5, color=C_SLATE),
            ], line_pt=18.4, space_after_pt=3.0),
            Para([
                Run("Reproducibility: ", size=14.5, bold=True, color=C_NAVY),
                Run("Branch rebuild-main · Seed 405106 · Zero-overlap grid splits · pytest 20/20 pass.", size=14.5, color=C_SLATE),
            ], line_pt=18.0),
        ],
        pad_lr_cm=0.02, pad_tb_cm=0.02, extra_cushion_cm=0.14, group=grp,
    )
    return y


def measure_section_height(fn: Callable[[SlideBuilder, float], float]) -> float:
    probe = SlideBuilder()
    end_y = fn(probe, 0.0)
    return end_y


def main() -> None:
    poster_dir = Path(__file__).resolve().parent
    fig_dir = poster_dir / "figures"
    out_pptx = poster_dir / "poster.pptx"

    with tempfile.TemporaryDirectory(prefix="p6_poster_pptx_") as tmp:
        work = Path(tmp)

        # 1. Compile remaining 5 pgfplots/case figures + 2 display equations at 350 DPI
        #    (Figure 1 & Figure 2 are built 100% natively as editable PPTX shapes/connectors)
        figs: dict[str, CompiledGraphic] = {}
        for key, tex_name in [
            ("fig2", "fig2_main_results.tex"),
            ("fig3", "fig3_cpat_ablation.tex"),
            ("fig4", "fig6_efficiency.tex"),
            ("fig5", "fig4_rf_strata.tex"),
            ("fig6", "fig5_case_studies.tex"),
        ]:
            src = (fig_dir / tex_name).read_text(encoding="utf-8")
            out_png = work / f"{key}.png"
            g = compile_standalone_graphic(src, out_png, work, key, dpi=350, transparent=True)
            figs[key] = g
            print(f"[PNG] {key:4s}: {g.px_w}x{g.px_h} px | natural {g.natural_w_cm:.2f}x{g.natural_h_cm:.2f} cm")

        eq1_tex = (
            r"\makebox[23.3cm][s]{\hfill"
            r"{\fontsize{16}{19}\selectfont"
            r"$\displaystyle \mathcal{L}_{\text{sample}}(\mathcal{B}) = \frac{1}{|\mathcal{B}|}\sum_{i \in \mathcal{B}} "
            r"\left( -\frac{1}{|y_i|} \sum_{j=1}^{|y_i|} \log p_\theta(y_{i,j} \mid x_i, y_{i,<j}) \right)$}"
            r"\hfill{\fontsize{16}{19}\selectfont(1)}}"
        )
        eq2_tex = (
            r"\makebox[23.3cm][s]{\hfill"
            r"{\fontsize{16}{19}\selectfont"
            r"$\displaystyle b(a, d) = \begin{cases} "
            r"\big((a_1, \dots, a_{t-1}),\; a_t\big), & r \in \{\text{coll},\text{oob},\text{illegal}\},\; 1 \le t \le L, \\ "
            r"\big((a_1, \dots, a_L),\; \text{EOS}\big), & r = \text{goal not reached},\; t = L + 1. "
            r"\end{cases}$}"
            r"\hfill{\fontsize{16}{19}\selectfont(2)}}"
        )
        figs["eq1"] = compile_standalone_graphic(eq1_tex, work / "eq1.png", work, "eq1", dpi=350, transparent=True)
        figs["eq2"] = compile_standalone_graphic(eq2_tex, work / "eq2.png", work, "eq2", dpi=350, transparent=True)
        print(f"[PNG] eq1 : {figs['eq1'].px_w}x{figs['eq1'].px_h} px | natural {figs['eq1'].natural_w_cm:.2f}x{figs['eq1'].natural_h_cm:.2f} cm")
        print(f"[PNG] eq2 : {figs['eq2'].px_w}x{figs['eq2'].px_h} px | natural {figs['eq2'].natural_w_cm:.2f}x{figs['eq2'].natural_h_cm:.2f} cm")

        # 2. Construct 56cm x 86cm slide with AFM auto-flow & exact spcPts leading
        sb = SlideBuilder()
        M = MARGIN_X_CM
        W = CONTENT_W_CM
        LX = LEFT_X_CM
        RX = RIGHT_X_CM
        CW = COL_W_CM

        # ---- TOP BRAND ACCENT BAR ----
        y = MARGIN_TOP_CM
        sb.add_rect("TopBarNavy", M, y, 36.0, 0.26, fill=C_NAVY, record_box=True, group="top")
        sb.add_rect("TopBarTeal", M + 36.0, y, W - 36.0, 0.26, fill=C_TEAL, record_box=True, group="top")
        y += 0.26 + 0.22

        # ---- LIGHT ACADEMIC HEADER (Times New Roman, Real Student IDs) ----
        y = sb.add_flow_textbox(
            "Eyebrow", M, y, W,
            [Para([Run(
                "HKUST (GUANGZHOU)  ·  AI THRUST, INFORMATION HUB  ·  AIAA 4051 NATURAL LANGUAGE PROCESSING (PROJECT 6)",
                size=16.0, bold=True, color=C_TEAL,
            )], align="ctr", line_pt=19.5)],
            pad_lr_cm=0.0, pad_tb_cm=0.02, extra_cushion_cm=0.08, group="top",
        )
        y += 0.14
        y = sb.add_flow_textbox(
            "MainTitle", M, y, W,
            [Para([Run("Counterfactual Prefix-Action Tabu Decoding", size=48.0, bold=True, color=C_NAVY)],
                  align="ctr", line_pt=55.0)],
            pad_lr_cm=0.0, pad_tb_cm=0.02, extra_cushion_cm=0.14, group="top",
        )
        y += 0.06
        y = sb.add_flow_textbox(
            "Subtitle", M, y, W,
            [Para([Run("Generate–Verify–Repair Grid Path Planning with a Unified Small Language Model",
                       size=24.0, bold=False, color=C_SLATE)], align="ctr", line_pt=29.0)],
            pad_lr_cm=0.0, pad_tb_cm=0.02, extra_cushion_cm=0.10, group="top",
        )
        y += 0.12
        y = sb.add_flow_textbox(
            "Authors", M, y, W,
            [Para([
                Run("Zihong Zhu ", size=20.5, bold=True, color=C_INK),
                Run("(50026640)", size=20.5, color=C_SLATE),
                Run("        ", size=20.5),
                Run("Yiyang Cai ", size=20.5, bold=True, color=C_INK),
                Run("(50026949)", size=20.5, color=C_SLATE),
                Run("        ", size=20.5),
                Run("Kedao Feng ", size=20.5, bold=True, color=C_INK),
                Run("(50026030)", size=20.5, color=C_SLATE),
            ], align="ctr", line_pt=25.0)],
            pad_lr_cm=0.0, pad_tb_cm=0.02, extra_cushion_cm=0.10, group="top",
        )
        y += 0.24

        # ---- FULL-WIDTH EXECUTIVE ABSTRACT (Dynamic Height, Top-Anchored, Zero Overflow) ----
        abs_paras = [
            Para([Run("Abstract", size=26.0, bold=True, color=C_NAVY)], line_pt=30.0, space_after_pt=3.5),
            Para([
                Run("Can a single compact encoder–decoder reliably plan, verify, and repair 6×6 grid paths under strict data budgets and unseen layouts? On PPNL, isolated small models collapse on direct generation, repeat failed plans verbatim under greedy repair, and miss obstacle collisions during neural self-verification. We propose a unified Flan-T5-base with ", size=20.0, color=C_INK),
                Run("sample-balanced loss", size=20.0, bold=True, color=C_INK),
                Run(" and ", size=20.0, color=C_INK),
                Run("Counterfactual Prefix-Action Tabu Decoding (CPAT)", size=20.0, bold=True, color=C_TEAL),
                Run(", converting symbolic first errors into hard subword prefix-trie bans. CPAT eliminates greedy repetition, lifts end-to-end success to ", size=20.0, color=C_INK),
                Run("76.7% ID / 75.0% OOD / 63.3% Dense", size=20.0, bold=True, color=C_TEAL),
                Run(" with ", size=20.0, color=C_INK),
                Run("zero regressions", size=20.0, bold=True, color=C_INK),
                Run(", and adds minimal overhead on a single GPU.", size=20.0, color=C_INK),
            ], align="l", line_pt=24.6),
        ]
        abs_text_x = M + 0.60
        abs_text_w = W - 1.10
        abs_h, abs_lines = measure_textbox_height(
            abs_paras, abs_text_w, pad_lr_cm=0.04, pad_tb_cm=0.26, extra_cushion_cm=0.20
        )
        sb.add_accent_card_bg(
            "AbstractBoxBG", M, y, W, abs_h,
            fill=C_SOFTBG, border_color=C_RULE, bar_color=C_NAVY,
            bar_w=0.18, adj=2400, record_box=True, group="top",
        )
        sb.add_textbox(
            "AbstractBoxText", abs_text_x, y, abs_text_w, abs_h, abs_paras,
            pad_lr_cm=0.04, pad_tb_cm=0.26, anchor="t", record_box=False,
        )
        print(f"[Flow] AbstractBox: y={y:.2f}..{y+abs_h:.2f} cm (h={abs_h:.2f} cm, worst lines={abs_lines})")
        y_cols_start = y + abs_h + 0.56

        # ---- TWO-PASS AUTO-BALANCED TWO-COLUMN BODY (\vfill equivalent) ----
        left_fns: list[Callable[[SlideBuilder, float], float]] = [
            lambda b, yy: render_sec1(b, LX, yy, CW, "top", figs),
            lambda b, yy: render_sec2(b, LX, yy, CW, "top", figs),
            lambda b, yy: render_sec3(b, LX, yy, CW, "top", figs),
        ]
        right_fns: list[Callable[[SlideBuilder, float], float]] = [
            lambda b, yy: render_sec4(b, RX, yy, CW, "top", figs),
            lambda b, yy: render_sec5(b, RX, yy, CW, "top", figs),
            lambda b, yy: render_sec6(b, RX, yy, CW, "top"),
        ]

        left_hs = [measure_section_height(fn) for fn in left_fns]
        right_hs = [measure_section_height(fn) for fn in right_fns]

        min_sec_gap = 0.70
        left_min_bottom = y_cols_start + sum(left_hs) + min_sec_gap * (len(left_hs) - 1)
        right_min_bottom = y_cols_start + sum(right_hs) + min_sec_gap * (len(right_hs) - 1)

        # Target balanced bottom matching poster.pdf proportions (~83.4..84.2 cm, inside 84.5 cm margin)
        y_target_bottom = max(83.20, left_min_bottom, right_min_bottom)
        if y_target_bottom > SLIDE_H_CM - MARGIN_BOT_CM:
            raise RuntimeError(
                f"Columns exceed bottom margin ({SLIDE_H_CM - MARGIN_BOT_CM:.2f} cm): "
                f"left_min={left_min_bottom:.2f}, right_min={right_min_bottom:.2f}"
            )

        left_gap = (y_target_bottom - y_cols_start - sum(left_hs)) / (len(left_hs) - 1)
        right_gap = (y_target_bottom - y_cols_start - sum(right_hs)) / (len(right_hs) - 1)

        print(
            f"[Flow] Cols start={y_cols_start:.2f} cm, target bottom={y_target_bottom:.2f} cm | "
            f"Left heights={[round(h,2) for h in left_hs]} (gap={left_gap:.2f} cm) | "
            f"Right heights={[round(h,2) for h in right_hs]} (gap={right_gap:.2f} cm)"
        )

        ly = y_cols_start
        for idx, fn in enumerate(left_fns):
            ly = fn(sb, ly)
            if idx < len(left_fns) - 1:
                ly += left_gap

        ry = y_cols_start
        for idx, fn in enumerate(right_fns):
            ry = fn(sb, ry)
            if idx < len(right_fns) - 1:
                ry += right_gap

        # ---- HARD GEOMETRY, OVERLAP & TEXT-OVERFLOW AUDIT ----
        sb.audit_layout()

        build_ooxml_pptx(sb, out_pptx)
        print(f"[OK] Wrote {out_pptx} ({out_pptx.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
