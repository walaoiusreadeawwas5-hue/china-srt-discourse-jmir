#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build editable BMC Medical Education Figure 1 in OmniGraffle 7.18.1 and export via Illustrator 2026.

Inherits the collision-audited 183-mm vector layout from `build_fig1_hrh_omnigraffle.py`
and updates text to the streamlined *BMC Medical Education* Dual-Concordant SSOT metrics.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from itertools import count
from math import copysign
import json
import os
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
OG = Path.home() / ".gemini/config/bin/omnigraffle-control"
AI = Path.home() / ".codex/tools/mac-scientific-drawing/venv/bin/cli-anything-illustrator"
ICONS = (
    Path.home()
    / ".gemini/config/plugins/scientific-drawing/assets"
    / "vector-bank/healthicons/public/icons/svg/filled"
)
WIDTH = 183 * 72 / 25.4
HEIGHT = 602
LEFT, RIGHT = 8, 266
COL = WIDTH / 2 - 15
ENV = {**os.environ, "OMNIGRAFFLE_ACTIVATE": "never", "CAI_NO_AUTOFOCUS": "1"}


def rgb(value: str) -> dict:
    return {channel: int(value[i : i + 2], 16) / 255 for channel, i in zip("rgb", (0, 2, 4))}


WHITE, INK, SLATE = map(rgb, ("FFFFFF", "111111", "1E293B"))
MUTED = rgb("334155")


def build_model() -> dict:
    nodes, lines, vectors = [], [], []

    def node(key, x, y, w, h, content="", *, size=7.2, bold=False, box=False):
        nodes.append(
            dict(
                id=key,
                x=x,
                y=y,
                width=w,
                height=h,
                text=content,
                style={
                    "font_name": "Arial-BoldMT" if bold else "ArialMT",
                    "text_size": size,
                    "text_alignment": "left",
                    "text_color": INK,
                    "fill_color": WHITE if box else None,
                    "stroke_color": SLATE if box else None,
                    "stroke_thickness": 0.75,
                    "shadow": False,
                    "corner_radius": 0,
                },
            )
        )

    def text(key, content, x, y, w, *, size=7.2, bold=False):
        node(key, x, y, w, 10, content, size=size, bold=bold)

    def box(key, title, body, x, y, w, h, *, icon=None, size=7.2):
        node(key, x, y, w, h, box=True)
        indent = 23 if icon else 7
        text(key + "_title", title, x + indent, y + 4, w - indent - 5, size=8.0, bold=True)
        for i, content in enumerate(body):
            text(f"{key}_line_{i+1}", content, x + indent, y + 15 + i * 9.7, w - indent - 5, size=size)
        if icon:
            vectors.append(
                dict(
                    id=key + "_icon",
                    asset_path=str(ICONS / icon),
                    x=x + 6,
                    y=y + 6,
                    width=13,
                    height=13,
                    fill_color=MUTED,
                    stroke_color=None,
                    stroke_thickness=0,
                )
            )

    def line(key, x1, y1, x2, y2, *, arrow=False):
        if (x1 == x2) == (y1 == y2):
            raise ValueError(f"{key} must contain one nonzero cardinal segment")
        if arrow and abs(x1 - x2) + abs(y1 - y2) < 14:
            raise ValueError(f"{key} has less than 14 pt into the target")
        if arrow:
            if x1 == x2:
                y2 += copysign(1.55, y2 - y1)
            else:
                x2 += copysign(1.55, x2 - x1)
        lines.append(
            dict(
                id=key,
                points=[dict(x=x1, y=y1), dict(x=x2, y=y2)],
                line_type="straight",
                head_type="FilledArrow" if arrow else "",
                tail_type="",
                stroke_color=SLATE,
                stroke_thickness=0.75,
            )
        )

    def down(key, x, y1, y2, *, arrow=True):
        line(key, x, y1, x, y2, arrow=arrow)

    def split(key, source_x, y1, bus_y, y2, x1, x2):
        down(key + "_stem", source_x, y1, bus_y, arrow=False)
        line(key + "_bus", x1, bus_y, x2, bus_y)
        down(key + "_left", x1, bus_y, y2)
        down(key + "_right", x2, bus_y, y2)

    def panel(letter, title, x, y, w):
        text(letter + "_letter", letter, x - 1, y, 13, size=9.6, bold=True)
        for i, row in enumerate(title.splitlines()):
            text(f"{letter}_heading_{i + 1}", row, x + 12, y + 1 + i * 10, w - 12, size=8.5, bold=True)

    x, w = LEFT, COL
    mid = x + w / 2
    panel("a", "Corpus construction, privacy tiers\n& eligibility screening", x, 4, w)
    box(
        "sources",
        "Public trainee discourse (Jan 2023–Nov 2026)",
        [
            "235 structured Chinese residency queries",
            "Bilibili, Zhihu and Douyin · 2,360 parent threads",
            "Median 2.0 units/thread (IQR 1.0–10.0)",
        ],
        x,
        27,
        w,
        46,
        icon="objects/register-book.svg",
    )
    down("sources_to_corpus", mid, 73, 89)
    box(
        "corpus",
        "De-identified primary corpus (N = 66,727)",
        [
            "825 Zhihu essays · 581 FunASR video transcripts",
            "65,321 comments (2,872 first-person nested replies)",
            "0 units with residual personal identifiers",
        ],
        x,
        89,
        w,
        46,
        icon="symbols/video.svg",
    )
    down("corpus_to_privacy", mid, 135, 151)
    box(
        "privacy",
        "Three-tier crisis privacy protocol",
        [
            "Routine narratives (61,552): paraphrased joint display",
            "Adverse-event commentary (5,138): heightened de-ID",
            "Acute crisis narratives (37): aggregate only, zero quotes",
        ],
        x,
        151,
        w,
        46,
    )
    down("privacy_to_gate", mid, 197, 213)
    box("gate", "Eligibility screening gate", ["N = 66,727 records screened offline"], x, 213, w, 26)
    inc_w, gap = 117, 8
    non_x, non_w = x + inc_w + gap, w - inc_w - gap
    inc_mid, non_mid = x + inc_w / 2, non_x + non_w / 2
    split("gate_split", mid, 239, 247, 263, inc_mid, non_mid)
    box(
        "included",
        "Substantive narratives",
        [
            "n = 43,838 (65.7%)",
            "Bilibili 40,189 (91.7%)",
            "Zhihu 2,441 (5.6%)",
            "Douyin 1,208 (2.8%)",
            "Weighted gate acc. 92.4%",
            "Weighted AC1 = 0.919",
        ],
        x,
        263,
        inc_w,
        76,
        size=6.55,
    )
    box(
        "nonincluded",
        "Non-included records",
        [
            "n = 22,889 (34.3%)",
            "Excluded 21,710 (32.5%)",
            "Off-topic 19,094",
            "Promo 1,603 · Didactic 1,013",
            "Unresolved 1,179 (1.8%)",
            "Insufficient context",
        ],
        non_x,
        263,
        non_w,
        76,
        size=6.55,
    )
    down("included_to_tracks", inc_mid, 339, 355)
    box(
        "tracks",
        "Dual-concordant resident pathways (n = 3,092)",
        [
            "710 parent threads · 2,535 unique authors",
            "Dual-track master’s 2,227 · Social-recruit 381",
            "Employer-sponsored 243 · Clinical doctoral 241",
            "78.0% direct lexical degree self-identifiers",
            "Single-coder explicit sets: 4,366 (Qwen) · 4,654 (Gemma)",
            "Unstated personal pathway: 34,943 (79.7% of 43,838)",
        ],
        x,
        355,
        w,
        77,
        size=6.9,
    )

    x = RIGHT
    w = WIDTH - RIGHT - 8
    mid = x + w / 2
    panel("b", "Two-round physician benchmark &\npathway classification validation", x, 4, w)
    box(
        "benchmark",
        "Two-round blinded physician benchmark",
        [
            "480 stratified units (development 160 · locked test 320)",
            "Two blinded resident physicians (gate kappa 0.87, AC1 0.94)",
            "100.0% physician four-pathway concordance (37/37)",
            "Blinded senior-physician adjudication of disagreements",
            "Offline crisis retention audit (37 unique crisis units)",
        ],
        x,
        27,
        w,
        68,
        icon="people/doctor.svg",
        size=6.95,
    )
    down("benchmark_to_settings", mid, 95, 111)
    box(
        "settings",
        "Independent ~30B open-weights local coders",
        [
            "100% offline inference · Structured JSON · Temperature 0.0",
        ],
        x,
        111,
        w,
        28,
    )
    model_w = (w - 10) / 2
    q_mid, g_mid = x + model_w / 2, x + model_w + 10 + model_w / 2
    split("coder_split", mid, 139, 147, 163, q_mid, g_mid)
    box(
        "qwen",
        "Alibaba Qwen3.8-27B",
        [
            "27B dense (8-bit local weights)",
            "Primary outcome coder",
            "Screens all N = 66,727 records",
            "Weighted gate AC1 = 0.919",
            "Weighted theme F1 = 0.737",
            "0.0% cross-pathway confusion",
            "95.3% reasoning abstention",
            "0.0% crisis safety refusals",
        ],
        x,
        163,
        model_w,
        98,
        size=6.4,
    )
    box(
        "gemma",
        "Google Gemma-4-31B-IT",
        [
            "31B dense (6-bit local weights)",
            "Independent cross-family coder",
            "Screens all N = 66,727 records",
            "Weighted gate AC1 = 0.894",
            "Weighted theme F1 = 0.793",
            "0.0% cross-pathway confusion",
            "Crisis retention 86.5% (32/37)",
            "0.0% crisis safety refusals",
        ],
        x + model_w + 10,
        163,
        model_w,
        98,
        size=6.4,
    )
    down("qwen_to_verification", q_mid, 261, 277)
    down("gemma_to_verification", g_mid, 261, 277)
    box(
        "verification",
        "Cross-family pathway accuracy audit",
        [
            "0.0% cross-pathway confusion on explicit benchmark (0/57)",
            "Unstated-track abstention: 86.8% dual · 95.3% with reasoning",
            "Four-pathway concordance across corpus: 97.2% (3,092/3,181)",
            "Split-coder & lexical self-ID checks eliminate circularity",
        ],
        x,
        277,
        w,
        60,
        size=6.95,
    )

    x, w = LEFT, WIDTH - 2 * LEFT
    panel("c", "Analytic cohorts & convergent mixed-methods synthesis", x, 440, w)
    left_sub_w = (COL - 8) / 2
    right_w = WIDTH - RIGHT - 8
    right_sub_w = (right_w - 8) / 2
    cohort_boxes = [
        ("explicit", "Primary four-pathway", ["n = 3,092 concordant", "710 parent threads"], LEFT, left_sub_w),
        ("stage", "Training-stage cohort", ["n = 11,099 explicit", "Pre-entry 4,731 · R1–R3 6,368"], LEFT + left_sub_w + 8, left_sub_w),
        ("backfill", "Backfill & single coders", ["Backfill n = 6,540", "Single n = 4,366 / 4,654"], RIGHT, right_sub_w),
        ("external", "Bias & platform checks", ["Misclassification QBA", "Non-Bilibili & external sets"], RIGHT + right_sub_w + 8, right_sub_w),
    ]
    centers = []
    for key, title, body, xx, bw in cohort_boxes:
        centers.append(xx + bw / 2)
        box(key, title, body, xx, 455, bw, 47, size=6.6)
        down(key + "_to_bus", centers[-1], 502, 511, arrow=False)
    line("cohort_bus", centers[0], 511, centers[-1], 511)
    down("bus_to_synthesis", WIDTH / 2, 511, 527)
    box(
        "synthesis",
        "Convergent statistical & qualitative integration",
        [
            "Primary estimator: Parent-thread-clustered modified Poisson regression (aPR, 95% CI, FDR q < .05)",
            "13 core residency outcomes across training load, identity, remuneration, career parity & coping",
            "Sensitivity checks: 1-per-author, active R1–R3, split-coder, lexical self-ID, two-phase IPW & QBA",
            "Qualitative integration: Reverse-search-protected joint display of routine narratives (Table 3)",
        ],
        x,
        527,
        w,
        67,
        size=7.0,
    )

    return dict(
        version=1,
        name="BMC Medical Education study design and pathway validation",
        canvas_size=dict(width=WIDTH, height=HEIGHT),
        groups=[
            dict(
                id="paper",
                x=0,
                y=0,
                width=WIDTH,
                height=HEIGHT,
                style=dict(fill_color=WHITE, stroke_color=None, shadow=False),
            )
        ],
        nodes=nodes,
        free_lines=lines,
        vectors=vectors,
        edges=[],
        images=[],
    )


def write_native_archive(model: dict, target: Path) -> None:
    source = ROOT / "outputs/figures/fig1_study_architecture/Figure1_Study_Architecture.graffle"
    with ZipFile(source) as archive:
        data = plistlib.loads(archive.read("data.plist"))
    sheet = data["Sheets"][0]
    original = sheet["GraphicsList"]
    icons = {
        Path(g["UserInfo"]["bindcraft.vectorAssetPath"]).name: g
        for g in original
        if "bindcraft.vectorAssetPath" in g.get("UserInfo", {})
    }
    ids = count(1)

    def point(x, y):
        return f"{{{x:.8f}, {y:.8f}}}"

    def bounds(x, y, w, h):
        return "{" + point(x, y) + ", " + point(w, h) + "}"

    def color(spec):
        return {**{channel: f"{value:.8f}" for channel, value in spec.items()}, "space": "srgb"}

    def paint(spec):
        return {"Color": color(spec)} if spec else {"Draws": "NO"}

    def meta(key, role):
        return {"bindcraft.diagramId": key, "bindcraft.workflowRole": role}

    def rtf(content, style):
        terms = []
        for char in content:
            if char in "{}\\":
                terms.append("\\" + char)
            elif ord(char) > 127:
                terms.append(f"\\u{ord(char)}?")
            else:
                terms.append(char)
        font, size = style["font_name"], style["text_size"]
        return (
            r"{\rtf1\ansi\uc1{\fonttbl{\f0 "
            + font
            + r";}}"
            r"{\colortbl;\red17\green17\blue17;}"
            rf"\pard\f0\cf1\fs{round(size * 2)}\fsmilli{round(size * 1000)}"
            + (r"\b " if font == "Arial-BoldMT" else " ")
            + "".join(terms)
            + "}"
        )

    objects = []
    for item in model["groups"] + model["nodes"]:
        style = item["style"]
        stroke = paint(style["stroke_color"])
        if style["stroke_color"] is not None:
            stroke["Width"] = style["stroke_thickness"]
        text_info = {"Align": 0, "TextAlongPathGlyphAnchor": "center"}
        if item.get("text"):
            text_info["Text"] = rtf(item["text"], style)
        objects.append(
            {
                "Class": "ShapedGraphic",
                "ID": next(ids),
                "Bounds": bounds(item["x"], item["y"], item["width"], item["height"]),
                "Style": {"fill": paint(style["fill_color"]), "stroke": stroke, "shadow": {"Draws": "NO"}},
                "Text": text_info,
                "UserInfo": meta(item["id"], "node"),
            }
        )

    for line_item in model["free_lines"]:
        points = [point(p["x"], p["y"]) for p in line_item["points"]]
        stroke = {"Color": color(line_item["stroke_color"]), "Width": line_item["stroke_thickness"], "Legacy": False}
        if line_item["head_type"]:
            stroke["HeadArrow"] = line_item["head_type"]
        objects.append(
            {
                "Class": "LineGraphic",
                "ID": next(ids),
                "AllowLabelDrop": False,
                "Points": points,
                "LogicalPath": {
                    "elements": [dict(element=op, point=pt) for op, pt in zip(("MOVETO", "LINETO"), points)]
                },
                "Style": {"fill": {"Draws": "NO"}, "stroke": stroke, "shadow": {"Draws": "NO"}},
                "UserInfo": meta(line_item["id"], "line"),
            }
        )

    def shift_icon(graphic, x, y, scale, source_x, source_y, fill):
        graphic["ID"] = next(ids)
        if "Bounds" in graphic:
            old_x, old_y, w, h = map(float, re.findall(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?", graphic["Bounds"]))
            graphic["Bounds"] = bounds(
                x + (old_x - source_x) * scale, y + (old_y - source_y) * scale, w * scale, h * scale
            )
            graphic["Style"]["fill"] = paint(fill)
        for child in graphic.get("Graphics", []):
            shift_icon(child, x, y, scale, source_x, source_y, fill)

    for item in model["vectors"]:
        graphic = deepcopy(icons[Path(item["asset_path"]).name])
        old = json.loads(graphic["UserInfo"]["bindcraft.vectorBounds"])
        shift_icon(graphic, item["x"], item["y"], item["width"] / old["width"], old["x"], old["y"], item["fill_color"])
        graphic["UserInfo"] = meta(item["id"], "vector")
        objects.append(graphic)

    sheet["SheetTitle"] = model["name"]
    sheet["CanvasSize"] = point(WIDTH, HEIGHT)
    sheet["BackgroundGraphic"]["Bounds"] = bounds(0, 0, WIDTH, HEIGHT)
    sheet["GraphicsList"] = list(reversed(objects))
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("data.plist", plistlib.dumps(data))


def run(tool: Path, *args) -> dict:
    output = subprocess.check_output([str(tool), *map(str, args)], env=ENV, text=True)
    result = json.loads(output)
    if result.get("ok") is False or result.get("errors"):
        raise RuntimeError(output)
    return result


def set_print_artboard(doc: str, height: float) -> None:
    script = f"""
    var doc = app.documents.getByName({json.dumps(doc)});
    var board = doc.artboards[0];
    var current = board.artboardRect;
    var midX = (current[0] + current[2]) / 2;
    var midY = (current[1] + current[3]) / 2;
    board.artboardRect = [midX - {WIDTH / 2}, midY + {height / 2},
                          midX + {WIDTH / 2}, midY - {height / 2}];
    """
    adapter = (
        "from cli_anything.illustrator.backend.mac import MacBackend; "
        "import sys; MacBackend()._osascript(sys.stdin.read(), 30)"
    )
    subprocess.run([str(AI.with_name("python")), "-c", adapter], input=script, text=True, env=ENV, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "submission_package_BMC_Med_Educ/figures")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    out = args.out_dir.resolve()
    names = [f"Figure_1.{ext}" for ext in ("graffle", "ai", "pdf", "png")]
    if not args.overwrite and any((out / name).exists() for name in names):
        parser.error("Figure 1 already exists. Use --overwrite to replace.")
    out.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        ["/usr/bin/osascript", "-e", 'tell application id "com.omnigroup.OmniGraffle7" to launch'],
        env=ENV,
        check=True,
    )
    with tempfile.TemporaryDirectory(prefix="bmc-figure-1-") as temp:
        work = Path(temp)
        graffle, ai, pdf, png = [work / name for name in names]
        raw_pdf = work / "source.pdf"
        layout = build_model()
        write_native_archive(layout, graffle)
        try:
            run(OG, "export", "--document", graffle, "--format", "pdf", "--output", raw_pdf)
        finally:
            run(OG, "close", "--document", graffle)

        opened = run(AI, "doc", "open", raw_pdf)["result"]
        doc = opened["name"]
        try:
            set_print_artboard(doc, HEIGHT)
            run(AI, "doc", "save-as", ai, "--doc", doc)
            doc = ai.name
            run(AI, "export", "pdf", pdf, "--doc", doc, "--no-editability")
            run(AI, "export", "png", png, "--doc", doc, "--dpi", "300")
            subprocess.run(
                ["/usr/bin/sips", "--setProperty", "dpiWidth", "300", "--setProperty", "dpiHeight", "300", str(png)],
                env=ENV,
                check=True,
                stdout=subprocess.DEVNULL,
            )
        finally:
            run(AI, "doc", "close", "--doc", doc, "--discard-changes")
        for name in names:
            shutil.copy2(work / name, out / name)
            print("[OK]", out / name)


if __name__ == "__main__":
    main()
