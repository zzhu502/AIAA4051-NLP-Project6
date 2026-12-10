#!/usr/bin/env python3
"""Build a natively editable 56cm x 86cm PowerPoint poster (poster/poster.pptx)
matching poster/poster.pdf in layout, 5-tier typography, and 3-color styling.

- All headings, body bullets, KPI cards, abstract, callouts, captions, references,
  and both data tables are 100% native editable PowerPoint elements (Arial).
- All 6 vector figures and 2 display equations are compiled standalone from the
  exact LaTeX sources and embedded as 300-DPI PNGs at exact physical aspect ratios.
- Zero external Python dependencies (pure Python standard library + pdflatex + pdftoppm).
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

CM_TO_EMU = 360000
PT_TO_100 = 100  # PowerPoint font size unit = hundredths of a point
SLIDE_W_CM = 56.0
SLIDE_H_CM = 86.0
FONT_MAIN = "Arial"

# Unified 3-Color System + Neutrals (matching poster.tex)
C_NAVY = "1B3B6F"
C_TEAL = "0E7C7B"
C_TEAL_DARK = "0B6362"
C_TEAL_BG = "EEF7F7"
C_TEAL_ROW = "EDF7F7"
C_TEAL_BORDER = "87C3C2"
C_NAVY_BG = "F0F3F8"
C_NAVY_BORDER = "99ACC7"
C_CRIMSON = "B91C1C"
C_CRIMSON_BG = "FDF3F3"
C_CRIMSON_BORDER = "E5A9A9"
C_SLATE = "475569"
C_SLATE_BG = "F4F6F9"
C_SLATE_BORDER = "B8C4D4"
C_INK = "1E293B"
C_SOFTBG = "F4F7FA"
C_RULE = "CBD5E1"
C_WHITE = "FFFFFF"


def cm(val: float) -> int:
    return int(round(val * CM_TO_EMU))


def png_dimensions(path: Path) -> tuple[int, int]:
    with open(path, "rb") as f:
        header = f.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a valid PNG: {path}")
    w, h = struct.unpack(">II", header[16:24])
    return w, h


STANDALONE_PREAMBLE = r"""\documentclass[border=3pt]{standalone}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{fix-cm}
\usepackage{anyfontsize}
\usepackage[scaled=0.95]{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{amsmath,amssymb,mathtools}
\usepackage{sfmath}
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


def compile_standalone_png(
    tex_body: str,
    out_png: Path,
    work_dir: Path,
    stem: str,
    dpi: int = 300,
    bg_hex: str | None = None,
) -> tuple[int, int]:
    """Compile a LaTeX snippet via standalone + pdflatex and render to crisp PNG."""
    tex_path = work_dir / f"{stem}.tex"
    if bg_hex:
        body = f"\\pagecolor[HTML]{{{bg_hex}}}\n{tex_body}"
    else:
        body = tex_body
    tex_path.write_text(STANDALONE_PREAMBLE + body + "\n\\end{document}\n", encoding="utf-8")
    proc = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
        cwd=work_dir,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pdflatex failed for {stem}:\n{proc.stdout[-1500:]}\n{proc.stderr}")
    pdf_path = work_dir / f"{stem}.pdf"
    out_prefix = work_dir / f"{stem}_out"
    subprocess.run(
        ["pdftoppm", "-png", "-r", str(dpi), "-singlefile", str(pdf_path), str(out_prefix)],
        check=True,
        capture_output=True,
    )
    rendered = work_dir / f"{stem}_out.png"
    shutil.copy2(rendered, out_png)
    return png_dimensions(out_png)


@dataclass
class Run:
    text: str
    size: float = 17.5
    bold: bool = False
    italic: bool = False
    color: str = C_INK
    font: str = FONT_MAIN


@dataclass
class Para:
    runs: list[Run]
    align: str = "l"  # l, ctr, r, just
    space_before_pt: float = 0.0
    space_after_pt: float = 0.0
    line_pct: int = 122000  # 1.22x line spacing
    bullet: bool = False
    bullet_color: str = C_TEAL


class SlideBuilder:
    def __init__(self) -> None:
        self._id = 2
        self.elements: list[str] = []
        self.images: list[tuple[str, Path, str]] = []  # (rId, png_path, media_name)
        self.boxes: list[tuple[str, float, float, float, float]] = []

    def next_id(self) -> int:
        val = self._id
        self._id += 1
        return val

    def _run_xml(self, r: Run) -> str:
        attrs = [f'lang="en-US"', f'sz="{int(round(r.size * PT_TO_100))}"', 'dirty="0"']
        if r.bold:
            attrs.append('b="1"')
        if r.italic:
            attrs.append('i="1"')
        return (
            f'<a:r><a:rPr {" ".join(attrs)}>'
            f'<a:solidFill><a:srgbClr val="{r.color}"/></a:solidFill>'
            f'<a:latin typeface="{r.font}"/>'
            f'<a:cs typeface="{r.font}"/>'
            f'</a:rPr><a:t>{escape(r.text)}</a:t></a:r>'
        )

    def _para_xml(self, p: Para) -> str:
        ppr_attrs = [f'algn="{p.align}"']
        if p.bullet:
            ppr_attrs.append('marL="260000"')
            ppr_attrs.append('indent="-210000"')
        inner = []
        if p.line_pct:
            inner.append(f'<a:lnSpc><a:spcPct val="{p.line_pct}"/></a:lnSpc>')
        if p.space_before_pt > 0:
            inner.append(f'<a:spcBef><a:spcPts val="{int(round(p.space_before_pt * 100))}"/></a:spcBef>')
        if p.space_after_pt > 0:
            inner.append(f'<a:spcAft><a:spcPts val="{int(round(p.space_after_pt * 100))}"/></a:spcAft>')
        if p.bullet:
            inner.append(f'<a:buClr><a:srgbClr val="{p.bullet_color}"/></a:buClr>')
            inner.append('<a:buSzPct val="72000"/>')
            inner.append(f'<a:buFont typeface="{FONT_MAIN}"/>')
            inner.append('<a:buChar char="■"/>')
        else:
            inner.append('<a:buNone/>')
        runs_xml = "".join(self._run_xml(r) for r in p.runs)
        return f'<a:p><a:pPr {" ".join(ppr_attrs)}>{"".join(inner)}</a:pPr>{runs_xml}</a:p>'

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
        adj: int = 3500,
    ) -> None:
        sid = self.next_id()
        geom = (
            f'<a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val {adj}"/></a:avLst></a:prstGeom>'
            if rounded
            else '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        )
        fill_xml = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
        if line_color:
            ln_w = int(round(line_pt * 12700))
            ln_xml = f'<a:ln w="{ln_w}"><a:solidFill><a:srgbClr val="{line_color}"/></a:solidFill></a:ln>'
        else:
            ln_xml = "<a:ln><a:noFill/></a:ln>"
        self.elements.append(
            f'<p:sp>'
            f'<p:nvSpPr><p:cNvPr id="{sid}" name="{escape(name)}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{cm(x)}" y="{cm(y)}"/><a:ext cx="{cm(w)}" cy="{cm(h)}"/></a:xfrm>'
            f'{geom}{fill_xml}{ln_xml}</p:spPr>'
            f'</p:sp>'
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
        adj: int = 3000,
        pad_lr_cm: float = 0.12,
        pad_tb_cm: float = 0.08,
        anchor: str = "t",  # t, ctr, b
        record_box: bool = True,
    ) -> None:
        sid = self.next_id()
        if record_box:
            self.boxes.append((name, x, y, w, h))
        geom = (
            f'<a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val {adj}"/></a:avLst></a:prstGeom>'
            if rounded
            else '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        )
        fill_xml = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
        if line_color:
            ln_w = int(round(line_pt * 12700))
            ln_xml = f'<a:ln w="{ln_w}"><a:solidFill><a:srgbClr val="{line_color}"/></a:solidFill></a:ln>'
        else:
            ln_xml = "<a:ln><a:noFill/></a:ln>"
        l_ins = cm(pad_lr_cm)
        t_ins = cm(pad_tb_cm)
        body_xml = "".join(self._para_xml(p) for p in paras)
        self.elements.append(
            f'<p:sp>'
            f'<p:nvSpPr><p:cNvPr id="{sid}" name="{escape(name)}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{cm(x)}" y="{cm(y)}"/><a:ext cx="{cm(w)}" cy="{cm(h)}"/></a:xfrm>'
            f'{geom}{fill_xml}{ln_xml}</p:spPr>'
            f'<p:txBody><a:bodyPr wrap="square" lIns="{l_ins}" tIns="{t_ins}" rIns="{l_ins}" bIns="{t_ins}" anchor="{anchor}">'
            f'<a:noAutofit/></a:bodyPr><a:lstStyle/>{body_xml}</p:txBody>'
            f'</p:sp>'
        )

    def add_section_header(self, num: str, title: str, x: float, y: float, w: float) -> float:
        """Draw unified Navy number pill + 24pt title + Teal/Gray rule. Returns y below header."""
        self.add_textbox(
            f"SecNum_{num}",
            x,
            y,
            0.95,
            0.92,
            [Para([Run(num, size=21.5, bold=True, color=C_WHITE)], align="ctr", line_pct=100000)],
            fill=C_NAVY,
            rounded=True,
            adj=14000,
            pad_lr_cm=0.04,
            pad_tb_cm=0.04,
            anchor="ctr",
            record_box=False,
        )
        self.add_textbox(
            f"SecTitle_{num}",
            x + 1.25,
            y - 0.04,
            w - 1.25,
            0.98,
            [Para([Run(title, size=23.5, bold=True, color=C_NAVY)], align="l", line_pct=105000)],
            pad_lr_cm=0.0,
            pad_tb_cm=0.04,
            anchor="ctr",
            record_box=False,
        )
        rule_y = y + 1.06
        self.add_rect(f"SecRuleTeal_{num}", x, rule_y, 3.8, 0.09, fill=C_TEAL)
        self.add_rect(f"SecRuleGray_{num}", x + 3.8, rule_y + 0.025, w - 3.8, 0.04, fill=C_RULE)
        return rule_y + 0.34

    def add_picture(
        self,
        name: str,
        png_path: Path,
        x: float,
        y: float,
        max_w: float,
        max_h: float,
        center_x: bool = True,
    ) -> tuple[float, float, float]:
        """Embed PNG preserving exact natural aspect ratio. Returns (actual_w, actual_h, bottom_y)."""
        px_w, px_h = png_dimensions(png_path)
        aspect = px_w / px_h
        w = max_w
        h = w / aspect
        if h > max_h:
            h = max_h
            w = h * aspect
        draw_x = x + (max_w - w) / 2.0 if center_x else x
        rid = f"rId{len(self.images) + 2}"
        media_name = f"image{len(self.images) + 1}.png"
        self.images.append((rid, png_path, media_name))
        sid = self.next_id()
        self.boxes.append((name, draw_x, y, w, h))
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
    ) -> float:
        """Build a clean native editable PowerPoint table (<a:tbl>). Returns bottom_y."""
        sid = self.next_id()
        total_w = sum(col_widths_cm)
        total_h = sum(row_heights_cm)
        self.boxes.append((name, x, y, total_w, total_h))

        grid_cols = "".join(f'<a:gridCol w="{cm(cw)}"/>' for cw in col_widths_cm)
        tr_xml_list = []
        n_rows = len(rows)
        for r_idx, row in enumerate(rows):
            rh = cm(row_heights_cm[r_idx])
            tc_xml_list = []
            for c_idx, cell in enumerate(row):
                if cell.get("hMerge"):
                    tc_xml_list.append('<a:tc hMerge="1"><a:txBody><a:bodyPr/><a:lstStyle/><a:p/></a:txBody><a:tcPr/></a:tc>')
                    continue
                if cell.get("vMerge"):
                    tc_xml_list.append('<a:tc vMerge="1"><a:txBody><a:bodyPr/><a:lstStyle/><a:p/></a:txBody><a:tcPr/></a:tc>')
                    continue

                attrs = []
                if cell.get("gridSpan", 1) > 1:
                    attrs.append(f'gridSpan="{cell["gridSpan"]}"')
                if cell.get("rowSpan", 1) > 1:
                    attrs.append(f'rowSpan="{cell["rowSpan"]}"')
                attr_str = (" " + " ".join(attrs)) if attrs else ""

                text = cell.get("text", "")
                align = cell.get("align", "r")
                bold = cell.get("bold", False)
                color = cell.get("color", C_INK)
                size = cell.get("size", 14.2)
                bg = cell.get("bg")
                top_rule = cell.get("top_rule")
                bot_rule = cell.get("bot_rule")

                lines = text.split("\n")
                p_xml = "".join(
                    self._para_xml(Para([Run(ln, size=size, bold=bold, color=color)], align=align, line_pct=108000))
                    for ln in lines
                )

                ln_parts = ['<a:lnL><a:noFill/></a:lnL>', '<a:lnR><a:noFill/></a:lnR>']
                if top_rule:
                    tw, tc = top_rule
                    ln_parts.append(f'<a:lnT w="{int(tw * 12700)}"><a:solidFill><a:srgbClr val="{tc}"/></a:solidFill></a:lnT>')
                else:
                    ln_parts.append('<a:lnT><a:noFill/></a:lnT>')
                if bot_rule:
                    bw, bc = bot_rule
                    ln_parts.append(f'<a:lnB w="{int(bw * 12700)}"><a:solidFill><a:srgbClr val="{bc}"/></a:solidFill></a:lnB>')
                else:
                    ln_parts.append('<a:lnB><a:noFill/></a:lnB>')

                fill_xml = f'<a:solidFill><a:srgbClr val="{bg}"/></a:solidFill>' if bg else "<a:noFill/>"
                tc_xml_list.append(
                    f'<a:tc{attr_str}>'
                    f'<a:txBody><a:bodyPr anchor="ctr"/><a:lstStyle/>{p_xml}</a:txBody>'
                    f'<a:tcPr marL="65000" marR="65000" marT="30000" marB="30000" anchor="ctr">'
                    f'{"".join(ln_parts)}{fill_xml}</a:tcPr>'
                    f'</a:tc>'
                )
            tr_xml_list.append(f'<a:tr h="{rh}">{"".join(tc_xml_list)}</a:tr>')

        self.elements.append(
            f'<p:graphicFrame>'
            f'<p:nvGraphicFramePr><p:cNvPr id="{sid}" name="{escape(name)}"/>'
            f'<p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>'
            f'<p:xfrm><a:off x="{cm(x)}" y="{cm(y)}"/><a:ext cx="{cm(total_w)}" cy="{cm(total_h)}"/></p:xfrm>'
            f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">'
            f'<a:tbl><a:tblPr firstRow="0" bandRow="0"/><a:tblGrid>{grid_cols}</a:tblGrid>{"".join(tr_xml_list)}</a:tbl>'
            f'</a:graphicData></a:graphic>'
            f'</p:graphicFrame>'
        )
        return y + total_h


def build_ooxml_pptx(sb: SlideBuilder, out_pptx: Path) -> None:
    """Write a complete, strictly compliant OOXML .pptx package."""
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
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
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

    table_styles = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:tblStyleLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" def="{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}"/>"""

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
    <a:fontScheme name="UnifiedSans">
      <a:majorFont><a:latin typeface="{FONT_MAIN}"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont>
      <a:minorFont><a:latin typeface="{FONT_MAIN}"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont>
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

    # Validate every XML document before zipping
    for fname, content in xml_files.items():
        ET.fromstring(content.encode("utf-8"))

    with zipfile.ZipFile(out_pptx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, content in xml_files.items():
            zf.writestr(fname, content.encode("utf-8"))
        for _, png_path, media_name in sb.images:
            zf.write(png_path, f"ppt/media/{media_name}")


def main() -> None:
    poster_dir = Path(__file__).resolve().parent
    fig_dir = poster_dir / "figures"
    out_pptx = poster_dir / "poster.pptx"

    with tempfile.TemporaryDirectory(prefix="p6_poster_pptx_") as tmp:
        work = Path(tmp)

        # 1. Compile all 6 vector figures + 2 display equations at 300 DPI (exact sequential order)
        fig_pngs: dict[str, Path] = {}
        for key, tex_name in [
            ("fig1", "fig1_pipeline.tex"),
            ("fig2", "fig2_main_results.tex"),
            ("fig3", "fig3_cpat_ablation.tex"),
            ("fig4", "fig6_efficiency.tex"),
            ("fig5", "fig4_rf_strata.tex"),
            ("fig6", "fig5_case_studies.tex"),
        ]:
            src = (fig_dir / tex_name).read_text(encoding="utf-8")
            out_png = work / f"{key}.png"
            w_px, h_px = compile_standalone_png(src, out_png, work, key, dpi=300)
            fig_pngs[key] = out_png
            print(f"[PNG] {key}: {w_px}x{h_px} px")

        # Display equations on matching softbg (#F4F7FA) for seamless integration inside Theory Card
        eq1_tex = (
            r"\fontsize{15}{18}\selectfont"
            r"$\displaystyle \mathcal{L}_{\text{sample}}(\mathcal{B}) = \frac{1}{|\mathcal{B}|}\sum_{i \in \mathcal{B}} "
            r"\left( -\frac{1}{|y_i|} \sum_{j=1}^{|y_i|} \log p_\theta(y_{i,j} \mid x_i, y_{i,<j}) \right) \qquad\text{(1)}$"
        )
        eq2_tex = (
            r"\fontsize{15}{18}\selectfont"
            r"$\displaystyle b(a, d) = \begin{cases} "
            r"\big((a_1, \dots, a_{t-1}),\; a_t\big), & r \in \{\text{coll},\text{oob},\text{illegal}\},\; 1 \le t \le L, \\ "
            r"\big((a_1, \dots, a_L),\; \text{EOS}\big), & r = \text{goal not reached},\; t = L + 1. "
            r"\end{cases} \qquad\text{(2)}$"
        )
        fig_pngs["eq1"] = work / "eq1.png"
        fig_pngs["eq2"] = work / "eq2.png"
        compile_standalone_png(eq1_tex, fig_pngs["eq1"], work, "eq1", dpi=300, bg_hex=C_SOFTBG)
        compile_standalone_png(eq2_tex, fig_pngs["eq2"], work, "eq2", dpi=300, bg_hex=C_SOFTBG)

        # 2. Construct exact 56cm x 86cm slide matching poster.pdf
        sb = SlideBuilder()
        M = 2.1       # Left/right margin
        W = 51.8      # Usable width
        LX = M        # Left col x = 2.1
        CW = 24.9     # Column width
        RX = M + CW + 2.0  # Right col x = 29.0

        # ---- TOP BRAND ACCENT BAR ----
        sb.add_rect("TopBarNavy", M, 1.55, 36.0, 0.26, fill=C_NAVY)
        sb.add_rect("TopBarTeal", M + 36.0, 1.55, 15.8, 0.26, fill=C_TEAL)

        # ---- LIGHT HEADER BLOCK (100% Native Editable) ----
        sb.add_textbox(
            "Eyebrow", M, 2.05, W, 0.80,
            [Para([Run("HKUST (GUANGZHOU)  ·  AI THRUST, INFORMATION HUB  ·  AIAA 4051 NATURAL LANGUAGE PROCESSING (PROJECT 6)",
                       size=14.8, bold=True, color=C_TEAL)], align="ctr", line_pct=105000)],
            pad_lr_cm=0.0, pad_tb_cm=0.02
        )
        sb.add_textbox(
            "MainTitle", M, 2.95, W, 2.10,
            [Para([Run("Counterfactual Prefix-Action Tabu Decoding", size=47.0, bold=True, color=C_NAVY)],
                  align="ctr", line_pct=105000)],
            pad_lr_cm=0.0, pad_tb_cm=0.02
        )
        sb.add_textbox(
            "Subtitle", M, 5.10, W, 1.15,
            [Para([Run("Generate–Verify–Repair Grid Path Planning with a Unified Small Language Model",
                       size=23.0, bold=False, color=C_SLATE)], align="ctr", line_pct=108000)],
            pad_lr_cm=0.0, pad_tb_cm=0.02
        )
        sb.add_textbox(
            "Authors", M, 6.24, W, 1.24,
            [
                Para([
                    Run("Zihong Zhu ", size=19.0, bold=True, color=C_INK),
                    Run("(50026640)", size=19.0, color=C_SLATE),
                    Run("        ", size=19.0),
                    Run("Yiyang Cai ", size=19.0, bold=True, color=C_INK),
                    Run("(50026949)", size=19.0, color=C_SLATE),
                    Run("        ", size=19.0),
                    Run("Kedao Feng ", size=19.0, bold=True, color=C_INK),
                    Run("(00000000)", size=19.0, color=C_SLATE),
                ], align="ctr", line_pct=105000, space_after_pt=2.5),
                Para([
                    Run("{zzhu502, ycai514, placeholder}@connect.hkust-gz.edu.cn", size=13.5, color=C_SLATE),
                ], align="ctr", line_pct=105000),
            ],
            pad_lr_cm=0.0, pad_tb_cm=0.02
        )

        # ---- 2-LINE EXECUTIVE ABSTRACT STRIP ----
        sb.add_textbox(
            "AbstractBox", M, 7.60, W, 2.40,
            [Para([
                Run("Abstract: ", size=16.2, bold=True, color=C_NAVY),
                Run("Can a single 248M encoder–decoder plan, verify, and repair 6×6 grid paths under ≤ 4,000 training examples and zero grid overlap? We pair sample-balanced multitask learning with ", size=16.2, color=C_INK),
                Run("Counterfactual Prefix-Action Tabu Decoding (CPAT)", size=16.2, bold=True, color=C_TEAL),
                Run(", which compiles symbolic execution errors into subword prefix-trie bans—eliminating ", size=16.2, color=C_INK),
                Run("96.8%", size=16.2, bold=True, color=C_INK),
                Run(" greedy repair repetition and lifting End-to-End Success Rate to ", size=16.2, color=C_INK),
                Run("76.7% / 75.0% / 63.3%", size=16.2, bold=True, color=C_INK),
                Run(" at only ", size=16.2, color=C_INK),
                Run("+4.5 ms/example", size=16.2, bold=True, color=C_INK),
                Run(".", size=16.2, color=C_INK),
            ], align="l", line_pct=126000)],
            fill=C_SOFTBG, line_color=C_RULE, line_pt=0.9, rounded=True, adj=3200,
            pad_lr_cm=0.55, pad_tb_cm=0.22, anchor="ctr"
        )
        sb.add_rect("AbstractLeftBar", M, 7.60, 0.18, 2.40, fill=C_NAVY)

        # ---- 3 SPACIOUS HERO KPI CARDS ----
        kpi_y = 10.42
        kpi_h = 3.00
        kpi_w = 16.58
        kpi_specs = [
            (M, C_TEAL, C_TEAL_BG, C_TEAL_BORDER, C_TEAL_DARK,
             "76.7% / 75.0% / 63.3%",
             "Primary E2E Success Rate (ID / OOD / Dense)",
             "+13.3–15.0 pp vs. Direct G  ·  18/18 Bootstrap CI > 0"),
            (M + 17.61, C_NAVY, C_NAVY_BG, C_NAVY_BORDER, C_NAVY,
             "72/76 → 0/76",
             "Round-1 Failed-Plan Repetition (Greedy → CPAT)",
             "Eliminates 90.9–96.8% verbatim collapse with 0 regressions"),
            (M + 35.22, C_SLATE, C_SLATE_BG, C_SLATE_BORDER, C_INK,
             "7.15 GPU-h · +4.5 ms",
             "Single 8GB RTX 4060 Ti (1 Unified Ckpt, 0 OOM)",
             "+4.5 ms/ex over Greedy  ·  2.81× faster than Self-Verify"),
        ]
        for idx, (kx, bar_c, bg_c, bd_c, num_c, big, mid, sub) in enumerate(kpi_specs, 1):
            sb.add_textbox(
                f"KPI_{idx}", kx, kpi_y, kpi_w, kpi_h,
                [
                    Para([Run(big, size=26.5, bold=True, color=num_c)], line_pct=108000, space_after_pt=4),
                    Para([Run(mid, size=14.8, bold=True, color=C_INK)], line_pct=112000, space_after_pt=2),
                    Para([Run(sub, size=13.8, color=C_SLATE)], line_pct=112000),
                ],
                fill=bg_c, line_color=bd_c, line_pt=1.0, rounded=True, adj=4000,
                pad_lr_cm=0.58, pad_tb_cm=0.22, anchor="ctr"
            )
            sb.add_rect(f"KPIBar_{idx}", kx, kpi_y, 0.24, kpi_h, fill=bar_c)

        # ====================================================================
        # LEFT COLUMN (x = 2.1, w = 24.9):
        #   1. Introduction & Protocol -> 2. Methodology & Theory -> 3. Experiments: Main Results
        # ====================================================================
        ly = 14.15

        # ---- SEC 1: INTRODUCTION & PROTOCOL ----
        ly = sb.add_section_header("1", "Introduction & Protocol", LX, ly, CW)
        sb.add_textbox(
            "Sec1Bullets", LX, ly, CW, 12.10,
            [
                Para([
                    Run("Task & Core Challenge: ", size=17.2, bold=True, color=C_INK),
                    Run("Given a 6×6 grid (s, g, O), a plan over {up, down, left, right} succeeds if it safely reaches g and matches BFS length L*. Under ≤ 250M params and ≤ 4,000 examples, small seq2seq models (i) memorize ", size=17.2, color=C_INK),
                    Run("Row-First", size=17.2, italic=True, color=C_INK),
                    Run(" (RF) shortcuts, (ii) repeat failed plans verbatim up to ", size=17.2, color=C_INK),
                    Run("96.8%", size=17.2, bold=True, color=C_INK),
                    Run(" in greedy repair, and (iii) miss obstacle collisions under neural self-verification.", size=17.2, color=C_INK),
                ], bullet=True, space_after_pt=8, line_pct=124000),
                Para([
                    Run("Zero-Leakage Split & Parity: ", size=17.2, bold=True, color=C_INK),
                    Run("817 official PPNL grids are partitioned by environment hash with ", size=17.2, color=C_INK),
                    Run("0 grid overlap", size=17.2, bold=True, color=C_INK),
                    Run(": 637 train (557 sub-train + 80 inner-val), 60 dev, 60 ID (1-error), 60 OOD (2-error), plus 150 sealed dense grids unlocked once at Step 5. Automated AST auditing yields ", size=17.2, color=C_INK),
                    Run("0 mismatches", size=17.2, bold=True, color=C_INK),
                    Run(" on 6,480 canonical plans.", size=17.2, color=C_INK),
                ], bullet=True, space_after_pt=8, line_pct=124000),
                Para([
                    Run("Contributions: ", size=17.2, bold=True, color=C_INK),
                    Run("(1) One unified 247.6M Flan-T5-base serving Generate, Verify-CoT, and Repair with sample-balanced loss; (2) ", size=17.2, color=C_INK),
                    Run("CPAT", size=17.2, bold=True, color=C_INK),
                    Run(" prefix-action tabu decoding with zero-regression guarantee; (3) strict E vs. S isolation exposing the neural collision localization boundary.", size=17.2, color=C_INK),
                ], bullet=True, space_after_pt=0, line_pct=124000),
            ],
            pad_lr_cm=0.05, pad_tb_cm=0.06
        )
        ly += 14.35

        # ---- SEC 2: METHODOLOGY & THEORY ----
        ly = sb.add_section_header("2", "Methodology & Theory", LX, ly, CW)
        _, _, ly = sb.add_picture("Fig1_Architecture", fig_pngs["fig1"], LX, ly, CW, 12.10)
        ly += 0.22
        sb.add_textbox(
            "Fig1Caption", LX, ly, CW, 2.10,
            [Para([
                Run("Figure 1. ", size=14.8, bold=True, color=C_SLATE),
                Run("One 247.6M Flan-T5-base checkpoint serves Generation, ST-CoT Verification, and State-Grounded Repair. The ", size=14.8, color=C_SLATE),
                Run("E Panel", size=14.8, bold=True, color=C_SLATE),
                Run(" compiles symbolic first errors into hard CPAT prefix bans; the ", size=14.8, color=C_SLATE),
                Run("S Panel", size=14.8, bold=True, color=C_SLATE),
                Run(" uses self-verification only (zero online executor calls).", size=14.8, color=C_SLATE),
            ], line_pct=120000)],
            pad_lr_cm=0.02, pad_tb_cm=0.02
        )
        ly += 2.32

        # Theory Card Container + Editable Theory Text + 300-DPI Equations (1) & (2)
        tc_y = ly
        tc_h = 12.25
        sb.add_rect("TheoryCardBG", LX, tc_y, CW, tc_h, fill=C_SOFTBG, line_color=C_NAVY_BORDER, line_pt=0.9, rounded=True, adj=2200)
        sb.add_rect("TheoryCardLeftBar", LX, tc_y, 0.16, tc_h, fill=C_NAVY)

        sb.add_textbox(
            "TheoryPart1", LX + 0.42, tc_y + 0.22, CW - 0.72, 1.80,
            [Para([
                Run("(1) Sample-Balanced Loss: ", size=15.0, bold=True, color=C_NAVY),
                Run("Standard token averaging devotes ~80% weight to long Verify traces (~33 tok) over short plans (~6 tok). Per-example normalization equalizes task gradients:", size=15.0, color=C_INK),
            ], line_pct=120000)],
            pad_lr_cm=0.02, pad_tb_cm=0.02, record_box=False
        )
        sb.add_picture("Eq1_SampleMean", fig_pngs["eq1"], LX + 1.0, tc_y + 2.10, CW - 2.0, 2.25)

        sb.add_textbox(
            "TheoryPart2", LX + 0.42, tc_y + 4.55, CW - 0.72, 1.75,
            [Para([
                Run("(2) CPAT Prefix-Action Tabu Edge: ", size=15.0, bold=True, color=C_TEAL),
                Run("Given plan a = (a₁, …, a_L) and 1-based first error d = (t, r), compile hard tabu edge b(a, d) = (π, ū) into a subword prefix trie over K ≤ 2 rounds:", size=15.0, color=C_INK),
            ], line_pct=120000)],
            pad_lr_cm=0.02, pad_tb_cm=0.02, record_box=False
        )
        sb.add_picture("Eq2_CPAT", fig_pngs["eq2"], LX + 0.8, tc_y + 6.40, CW - 1.6, 2.50)

        sb.add_textbox(
            "TheoryPart3", LX + 0.42, tc_y + 9.20, CW - 0.72, 2.80,
            [Para([
                Run("(3) Zero-Regression Monotonicity: ", size=15.0, bold=True, color=C_NAVY),
                Run("Certified-valid early stopping + deterministic candidate pool guarantees monotonic success sets S₀ ⊆ S₁ ⊆ S₂ (", size=15.0, color=C_INK),
                Run("0 regressions", size=15.0, bold=True, color=C_INK),
                Run(", ", size=15.0, color=C_INK),
                Run("0", size=15.0, bold=True, color=C_INK),
                Run(" infeasible EOS fallbacks across all splits).", size=15.0, color=C_INK),
            ], line_pct=122000)],
            pad_lr_cm=0.02, pad_tb_cm=0.02, record_box=False
        )
        ly = tc_y + tc_h + 2.25

        # ---- SEC 3: EXPERIMENTS: MAIN RESULTS ----
        ly = sb.add_section_header("3", "Experiments: Main Results", LX, ly, CW)
        _, _, ly = sb.add_picture("Fig2_MainResults", fig_pngs["fig2"], LX, ly, CW, 7.00)
        ly += 0.16
        sb.add_textbox(
            "Fig2Caption", LX, ly, CW, 1.55,
            [Para([
                Run("Figure 2. ", size=14.8, bold=True, color=C_SLATE),
                Run("Headline End-to-End Success Rate (N=60/split; Opt = SR on all valid plans). Primary + CPAT beats Row-First on every split (+8.3 to +15.0 pp); Aug-4k + CPAT reaches 80.0% OOD and 71.7% Dense.", size=14.8, color=C_SLATE),
            ], line_pct=118000)],
            pad_lr_cm=0.02, pad_tb_cm=0.02
        )
        ly += 1.82

        # Native Editable Table 1: Aligned Test Metrics
        t1_cols = [4.0, 2.7, 2.5, 2.5, 2.5, 2.5, 2.7, 2.7, 2.8]
        t1_rows = [
            [
                {"text": "", "align": "l", "bold": True, "size": 14.0, "top_rule": (1.4, C_NAVY)},
                {"text": "", "align": "l", "bold": True, "size": 14.0, "top_rule": (1.4, C_NAVY)},
                {"text": "Dir. G", "align": "r", "bold": True, "size": 14.0, "top_rule": (1.4, C_NAVY), "bot_rule": (0.6, C_RULE)},
                {"text": "Verify", "align": "r", "bold": True, "size": 14.0, "top_rule": (1.4, C_NAVY), "bot_rule": (0.6, C_RULE)},
                {"text": "Ctrl E (70)", "align": "ctr", "bold": True, "size": 14.0, "gridSpan": 2, "top_rule": (1.4, C_NAVY), "bot_rule": (0.6, C_RULE)},
                {"hMerge": True},
                {"text": "E2E CPAT (60)", "align": "ctr", "bold": True, "size": 14.0, "gridSpan": 2, "top_rule": (1.4, C_NAVY), "bot_rule": (0.6, C_RULE)},
                {"hMerge": True},
                {"text": "Self-Ver", "align": "r", "bold": True, "size": 14.0, "top_rule": (1.4, C_NAVY), "bot_rule": (0.6, C_RULE)},
            ],
            [
                {"text": "Model", "align": "l", "bold": True, "size": 14.0, "bot_rule": (0.9, C_NAVY)},
                {"text": "Split", "align": "l", "bold": True, "size": 14.0, "bot_rule": (0.9, C_NAVY)},
                {"text": "SR", "align": "r", "size": 14.0, "bot_rule": (0.9, C_NAVY)},
                {"text": "F1", "align": "r", "size": 14.0, "bot_rule": (0.9, C_NAVY)},
                {"text": "K=1", "align": "r", "size": 14.0, "bot_rule": (0.9, C_NAVY)},
                {"text": "K=2", "align": "r", "size": 14.0, "bot_rule": (0.9, C_NAVY)},
                {"text": "SR", "align": "r", "size": 14.0, "bot_rule": (0.9, C_NAVY)},
                {"text": "Feas", "align": "r", "size": 14.0, "bot_rule": (0.9, C_NAVY)},
                {"text": "S SR", "align": "r", "size": 14.0, "bot_rule": (0.9, C_NAVY)},
            ],
            [
                {"text": "Primary\n(Std)", "align": "l", "bold": True, "rowSpan": 3, "bg": C_TEAL_ROW, "bot_rule": (0.6, C_RULE)},
                {"text": "ID", "align": "l", "bg": C_TEAL_ROW},
                {"text": "63.3", "align": "r", "bg": C_TEAL_ROW},
                {"text": "72.5", "align": "r", "bg": C_TEAL_ROW},
                {"text": "64.3", "align": "r", "bold": True, "bg": C_TEAL_ROW},
                {"text": "80.0", "align": "r", "bold": True, "bg": C_TEAL_ROW},
                {"text": "76.7", "align": "r", "bold": True, "color": C_TEAL_DARK, "bg": C_TEAL_ROW},
                {"text": "96.7", "align": "r", "bold": True, "bg": C_TEAL_ROW},
                {"text": "65.0", "align": "r", "bg": C_TEAL_ROW},
            ],
            [
                {"vMerge": True},
                {"text": "OOD", "align": "l", "bg": C_TEAL_ROW},
                {"text": "61.7", "align": "r", "bold": True, "bg": C_TEAL_ROW},
                {"text": "76.2", "align": "r", "bg": C_TEAL_ROW},
                {"text": "47.1", "align": "r", "bold": True, "bg": C_TEAL_ROW},
                {"text": "68.6", "align": "r", "bold": True, "bg": C_TEAL_ROW},
                {"text": "75.0", "align": "r", "bg": C_TEAL_ROW},
                {"text": "96.7", "align": "r", "bg": C_TEAL_ROW},
                {"text": "63.3", "align": "r", "bold": True, "bg": C_TEAL_ROW},
            ],
            [
                {"vMerge": True},
                {"text": "Dense", "align": "l", "bg": C_TEAL_ROW, "bot_rule": (0.6, C_RULE)},
                {"text": "48.3", "align": "r", "bold": True, "bg": C_TEAL_ROW, "bot_rule": (0.6, C_RULE)},
                {"text": "73.8", "align": "r", "bg": C_TEAL_ROW, "bot_rule": (0.6, C_RULE)},
                {"text": "68.6", "align": "r", "bold": True, "bg": C_TEAL_ROW, "bot_rule": (0.6, C_RULE)},
                {"text": "74.3", "align": "r", "bg": C_TEAL_ROW, "bot_rule": (0.6, C_RULE)},
                {"text": "63.3", "align": "r", "bg": C_TEAL_ROW, "bot_rule": (0.6, C_RULE)},
                {"text": "88.3", "align": "r", "bg": C_TEAL_ROW, "bot_rule": (0.6, C_RULE)},
                {"text": "48.3", "align": "r", "bold": True, "bg": C_TEAL_ROW, "bot_rule": (0.6, C_RULE)},
            ],
            [
                {"text": "Aug-4k\n(De-Short.)", "align": "l", "bold": True, "rowSpan": 3, "bot_rule": (1.4, C_NAVY)},
                {"text": "ID", "align": "l"},
                {"text": "70.0", "align": "r", "bold": True},
                {"text": "74.2", "align": "r"},
                {"text": "54.3", "align": "r"},
                {"text": "70.0", "align": "r"},
                {"text": "75.0", "align": "r"},
                {"text": "95.0", "align": "r"},
                {"text": "68.3", "align": "r", "bold": True},
            ],
            [
                {"vMerge": True},
                {"text": "OOD", "align": "l"},
                {"text": "55.0", "align": "r"},
                {"text": "76.4", "align": "r"},
                {"text": "38.6", "align": "r"},
                {"text": "65.7", "align": "r"},
                {"text": "80.0", "align": "r", "bold": True},
                {"text": "98.3", "align": "r", "bold": True},
                {"text": "55.0", "align": "r"},
            ],
            [
                {"vMerge": True},
                {"text": "Dense", "align": "l", "bot_rule": (1.4, C_NAVY)},
                {"text": "40.0", "align": "r", "bot_rule": (1.4, C_NAVY)},
                {"text": "75.3", "align": "r", "bot_rule": (1.4, C_NAVY)},
                {"text": "60.0", "align": "r", "bot_rule": (1.4, C_NAVY)},
                {"text": "78.6", "align": "r", "bold": True, "bot_rule": (1.4, C_NAVY)},
                {"text": "71.7", "align": "r", "bold": True, "bot_rule": (1.4, C_NAVY)},
                {"text": "93.3", "align": "r", "bold": True, "bot_rule": (1.4, C_NAVY)},
                {"text": "40.0", "align": "r", "bot_rule": (1.4, C_NAVY)},
            ],
        ]
        ly = sb.add_table("Table1_MainMetrics", LX, ly, t1_cols, [0.76, 0.74, 0.76, 0.76, 0.76, 0.76, 0.76, 0.78], t1_rows)
        ly += 0.16
        sb.add_textbox(
            "Table1Caption", LX, ly, CW, 3.20,
            [Para([
                Run("Table 1. ", size=14.6, bold=True, color=C_SLATE),
                Run("Aligned test metrics (all %). ", size=14.6, color=C_SLATE),
                Run("One-shot Dev M0 selection: ", size=14.6, bold=True, color=C_SLATE),
                Run("Flan-T5-base (", size=14.6, color=C_SLATE),
                Run("0.288", size=14.6, bold=True, color=C_TEAL_DARK),
                Run(") > T5-small (0.282) > BART (0.277); across all ", size=14.6, color=C_SLATE),
                Run("5", size=14.6, bold=True, color=C_SLATE),
                Run(" searched inner-val configs, isolated 1.2k-sample M0 Gen collapses to ", size=14.6, color=C_SLATE),
                Run("0.0–1.7%", size=14.6, bold=True, color=C_SLATE),
                Run(" (test 0.0%). ", size=14.6, color=C_SLATE),
                Run("Bootstrap (B=2,000): ", size=14.6, bold=True, color=C_SLATE),
                Run("18/18", size=14.6, bold=True, color=C_SLATE),
                Run(" within-arm CPAT CIs > 0; OOD Round 2 rescues ", size=14.6, color=C_SLATE),
                Run("+15", size=14.6, bold=True, color=C_SLATE),
                Run(" plans (33→48, 0 reg.); token-mean loss lifts Verify F1 to 82–90% at −5.0 to −11.7 pp E2E cost.", size=14.6, color=C_SLATE),
            ], line_pct=118000)],
            pad_lr_cm=0.02, pad_tb_cm=0.02
        )

        # ====================================================================
        # RIGHT COLUMN (x = 29.0, w = 24.9):
        #   4. Ablation & Efficiency -> 5. Error Analysis & Case Studies -> 6. Conclusion & References
        # ====================================================================
        ry = 14.15

        # ---- SEC 4: ABLATION & EFFICIENCY ----
        ry = sb.add_section_header("4", "Ablation & Efficiency", RX, ry, CW)
        _, _, ry = sb.add_picture("Fig3_Ablation", fig_pngs["fig3"], RX, ry, CW, 8.20)
        ry += 0.18
        sb.add_textbox(
            "Fig3Caption", RX, ry, CW, 2.05,
            [Para([
                Run("Figure 3. ", size=14.8, bold=True, color=C_SLATE),
                Run("Identical frozen Primary weights across decoding arms. (a) Syntax grammar (+0.0 pp) and whole-path ban (+0–1.7 pp) stall near greedy, whereas CPAT jumps +11.7–13.3 pp E2E. (b) CPAT cuts Round-1 failed-plan repetition from 72/76 (90.9–96.8%) to 0/76.", size=14.8, color=C_SLATE),
            ], line_pct=118000)],
            pad_lr_cm=0.02, pad_tb_cm=0.02
        )
        ry += 2.22

        sb.add_textbox(
            "Sec4Bullets", RX, ry, CW, 4.70,
            [
                Para([
                    Run("Prefix Tabu Beats Syntax: ", size=17.0, bold=True, color=C_INK),
                    Run("Valid action grammar alone cannot escape mode-collapsed repair; banning the failed prefix edge forces targeted branching at step t.", size=17.0, color=C_INK),
                ], bullet=True, space_after_pt=6, line_pct=122000),
                Para([
                    Run("Controlled Repair Leap: ", size=17.0, bold=True, color=C_INK),
                    Run("On the same checkpoint, CPAT boosts K=2 Controlled Repair by ", size=17.0, color=C_INK),
                    Run("+21.4 pp", size=17.0, bold=True, color=C_TEAL_DARK),
                    Run(" (ID: 58.6→80.0%) and ", size=17.0, color=C_INK),
                    Run("+18.6 pp", size=17.0, bold=True, color=C_TEAL_DARK),
                    Run(" (Dense: 55.7→74.3%).", size=17.0, color=C_INK),
                ], bullet=True, space_after_pt=0, line_pct=122000),
            ],
            pad_lr_cm=0.05, pad_tb_cm=0.04
        )
        ry += 4.95

        _, _, ry = sb.add_picture("Fig4_Pareto", fig_pngs["fig4"], RX, ry, CW, 7.30)
        ry += 0.16
        sb.add_textbox(
            "Fig4Caption", RX, ry, CW, 2.05,
            [Para([
                Run("Figure 4. ", size=14.8, bold=True, color=C_SLATE),
                Run("Exact 3-point Quality–Latency frontier (Direct G → Greedy → Aug-4k CPAT). Primary CPAT adds +4.5 ms/ex for +12.8 pp mean E2E SR (2.81× faster than Self-Verify). Single RTX 4060 Ti compute: ", size=14.8, color=C_SLATE),
                Run("7.15/20 GPU-h", size=14.8, bold=True, color=C_SLATE),
                Run(" (35.8%), peak ", size=14.8, color=C_SLATE),
                Run("4.80 GB", size=14.8, bold=True, color=C_SLATE),
                Run(" VRAM (0 OOM), ", size=14.8, color=C_SLATE),
                Run("0.026 ms", size=14.8, bold=True, color=C_SLATE),
                Run("/check.", size=14.8, color=C_SLATE),
            ], line_pct=118000)],
            pad_lr_cm=0.02, pad_tb_cm=0.02
        )
        ry += 2.75

        # ---- SEC 5: ERROR ANALYSIS & CASE STUDIES ----
        ry = sb.add_section_header("5", "Error Analysis & Case Studies", RX, ry, CW)
        row_y = ry
        _, fig5_h, _ = sb.add_picture("Fig5_DenseStrata", fig_pngs["fig5"], RX, row_y + 0.08, 12.6, 8.60, center_x=False)

        # Two crisp bottleneck cards on right of Fig 5
        card_x = RX + 13.1
        card_w = CW - 13.1  # 11.8 cm
        sb.add_textbox(
            "Card_DeShortcut", card_x, row_y, card_w, 3.85,
            [
                Para([Run("De-Shortcutting Trade-Off:", size=14.8, bold=True, color=C_TEAL_DARK)], line_pct=115000, space_after_pt=3),
                Para([
                    Run("Aug-4k + CPAT lifts Dense reorder rescues ", size=14.4, color=C_INK),
                    Run("1/25 → 20/25", size=14.4, bold=True, color=C_INK),
                    Run(" (total 38→43/60), trading off RF-Valid (29→23; cross-arm CI spans 0 at N=60).", size=14.4, color=C_INK),
                ], line_pct=120000),
            ],
            fill=C_SOFTBG, line_color=C_TEAL_BORDER, line_pt=0.9, rounded=True, adj=3200,
            pad_lr_cm=0.38, pad_tb_cm=0.18, anchor="ctr"
        )
        sb.add_rect("Card_DeShortcutBar", card_x, row_y, 0.15, 3.85, fill=C_TEAL)

        c2_y = row_y + 4.15
        sb.add_textbox(
            "Card_Collision", card_x, c2_y, card_w, 4.45,
            [
                Para([Run("Collision Blind Spot (0/9):", size=14.8, bold=True, color=C_CRIMSON)], line_pct=115000, space_after_pt=3),
                Para([
                    Run("ST-CoT localizes illegal (8–9/9) & OOB (5–9/9), yet scores ", size=14.4, color=C_INK),
                    Run("0/9", size=14.4, bold=True, color=C_INK),
                    Run(" on collision steps across all 8 arms—stalling S near G, whereas symbolic CPAT fixes ", size=14.4, color=C_INK),
                    Run("15/18, 9/18, 13/18", size=14.4, bold=True, color=C_INK),
                    Run(" collisions.", size=14.4, color=C_INK),
                ], line_pct=120000),
            ],
            fill=C_CRIMSON_BG, line_color=C_CRIMSON_BORDER, line_pt=0.9, rounded=True, adj=3200,
            pad_lr_cm=0.38, pad_tb_cm=0.18, anchor="ctr"
        )
        sb.add_rect("Card_CollisionBar", card_x, c2_y, 0.15, 4.45, fill=C_CRIMSON)

        ry = row_y + max(fig5_h + 0.15, 8.70)
        sb.add_textbox(
            "Fig5Caption", RX, ry, CW, 1.55,
            [Para([
                Run("Figure 5. ", size=14.8, bold=True, color=C_SLATE),
                Run("Row-First stratum breakdown on sealed Dense split (N=60), showing how de-shortcutting and CPAT unlock reorder cases while exposing the neural collision localization bottleneck.", size=14.8, color=C_SLATE),
            ], line_pct=118000)],
            pad_lr_cm=0.02, pad_tb_cm=0.02
        )
        ry += 1.78

        _, _, ry = sb.add_picture("Fig6_CaseStudies", fig_pngs["fig6"], RX, ry, CW, 12.10)
        ry += 0.18
        sb.add_textbox(
            "Fig6Caption", RX, ry, CW, 1.75,
            [Para([
                Run("Figure 6. ", size=14.8, bold=True, color=C_SLATE),
                Run("Verbatim Step 5 traces (1-based step; 0-based [r,c]). (a) Accumulated CPAT prefix bans discover a 6-step optimal detour; (b) ST-CoT prints obstacle hit ", size=14.8, color=C_SLATE),
                Run("2:3,4", size=14.8, bold=True, color=C_SLATE),
                Run(" yet misses the collision and hallucinates goal match.", size=14.8, color=C_SLATE),
            ], line_pct=118000)],
            pad_lr_cm=0.02, pad_tb_cm=0.02
        )
        ry += 2.65

        # ---- SEC 6: CONCLUSION & REFERENCES ----
        ry = sb.add_section_header("6", "Conclusion & References", RX, ry, CW)
        sb.add_textbox(
            "Sec6Takeaways", RX, ry, CW, 7.15,
            [
                Para([
                    Run("Closed-Loop Leap: ", size=17.0, bold=True, color=C_INK),
                    Run("One 248M unified Flan-T5-base with sample-balanced loss + CPAT rises from 0% (M0 per-task) to ", size=17.0, color=C_INK),
                    Run("76.7 / 75.0 / 63.3%", size=17.0, bold=True, color=C_INK),
                    Run(" E2E SR (Feas 96.7 / 96.7 / 88.3%, 0 regressions).", size=17.0, color=C_INK),
                ], bullet=True, space_after_pt=7, line_pct=122000),
                Para([
                    Run("Targeted Tabu Over Syntax: ", size=17.0, bold=True, color=C_INK),
                    Run("Prefix-action banning eliminates 72/76 → 0/76 greedy repetition at +4.5 ms/ex, where grammar constraints (+0 pp) fail to move the needle.", size=17.0, color=C_INK),
                ], bullet=True, space_after_pt=7, line_pct=122000),
                Para([
                    Run("Neuro-Symbolic Boundary: ", size=17.0, bold=True, color=C_INK),
                    Run("Unordered obstacle lookup stalls neural self-verification (0/9 collision localization), making 0.026 ms symbolic checks (13,400× faster) decisive for small-LM planning.", size=17.0, color=C_INK),
                ], bullet=True, space_after_pt=0, line_pct=122000),
            ],
            pad_lr_cm=0.05, pad_tb_cm=0.04
        )
        ry += 7.40
        sb.add_rect("RefDivider", RX, ry, CW, 0.04, fill=C_RULE)
        ry += 0.22
        sb.add_textbox(
            "ReferencesFooter", RX, ry, CW, 2.55,
            [
                Para([
                    Run("References: ", size=14.0, bold=True, color=C_SLATE),
                    Run("[1] Aghzal et al., ", size=14.0, color=C_SLATE),
                    Run("PPNL", size=14.0, italic=True, color=C_SLATE),
                    Run(", ICLR-W 2024.  [2] Kambhampati et al., ", size=14.0, color=C_SLATE),
                    Run("LLM-Modulo", size=14.0, italic=True, color=C_SLATE),
                    Run(", ICML 2024.  [3] Huang et al., ", size=14.0, color=C_SLATE),
                    Run("LLMs Cannot Self-Correct", size=14.0, italic=True, color=C_SLATE),
                    Run(", ICLR 2024.  [4] Chung et al., ", size=14.0, color=C_SLATE),
                    Run("Flan-T5", size=14.0, italic=True, color=C_SLATE),
                    Run(", JMLR 2024.  [5] Willard & Louf, ", size=14.0, color=C_SLATE),
                    Run("Guided Generation", size=14.0, italic=True, color=C_SLATE),
                    Run(", 2023.", size=14.0, color=C_SLATE),
                ], line_pct=118000, space_after_pt=4),
                Para([
                    Run("Reproducibility: ", size=14.0, bold=True, color=C_NAVY),
                    Run("Branch rebuild-main  ·  Seed 405106  ·  Zero-overlap grid splits  ·  pytest 20/20 pass.", size=14.0, color=C_SLATE),
                ], line_pct=115000),
            ],
            pad_lr_cm=0.02, pad_tb_cm=0.02
        )

        # ---- GEOMETRY AUDIT ----
        max_bottom = 0.0
        for name, bx, by, bw, bh in sb.boxes:
            if bx < 0 or by < 0 or bx + bw > SLIDE_W_CM + 0.01 or by + bh > SLIDE_H_CM + 0.01:
                raise RuntimeError(f"Out of bounds: {name} ({bx:.2f}, {by:.2f}, {bw:.2f}, {bh:.2f})")
            max_bottom = max(max_bottom, by + bh)
        print(f"[Audit] All {len(sb.boxes)} boxes within 56x86cm canvas; max bottom y = {max_bottom:.2f} cm / 86.00 cm")
        print(f"[Audit] Native elements: {len(sb.elements)}, Embedded 300-DPI PNGs: {len(sb.images)}")

        build_ooxml_pptx(sb, out_pptx)
        print(f"[OK] Wrote {out_pptx} ({out_pptx.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
