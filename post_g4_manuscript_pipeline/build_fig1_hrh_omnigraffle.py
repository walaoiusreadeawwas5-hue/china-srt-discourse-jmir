#!/usr/bin/env python3
"""Build the editable HRH study diagram in OmniGraffle and export via Illustrator.

HealthIcons (CC0) supplies the register book, video and physician vector assets.
The source uses the frozen Uniform Dual-Dense submission counts.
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
ICONS = (Path.home() / ".gemini/config/plugins/scientific-drawing/assets"
         / "vector-bank/healthicons/public/icons/svg/filled")
WIDTH = 183 * 72 / 25.4
HEIGHT = 602
LEFT, RIGHT = 8, 266
COL = WIDTH / 2 - 15
ENV = {**os.environ, "OMNIGRAFFLE_ACTIVATE": "never", "CAI_NO_AUTOFOCUS": "1"}


def rgb(value: str) -> dict:
    return {channel: int(value[i:i + 2], 16) / 255
            for channel, i in zip("rgb", (0, 2, 4))}


WHITE, INK, SLATE = map(rgb, ("FFFFFF", "111111", "1E293B"))
MUTED = rgb("334155")


def build_model() -> dict:
    nodes, lines, vectors = [], [], []

    def node(key, x, y, w, h, content="", *, size=7.2, bold=False, box=False):
        nodes.append(dict(id=key, x=x, y=y, width=w, height=h, text=content, style={
            "font_name": "Arial-BoldMT" if bold else "ArialMT",
            "text_size": size, "text_alignment": "left", "text_color": INK,
            "fill_color": WHITE if box else None, "stroke_color": SLATE if box else None,
            "stroke_thickness": 0.75, "shadow": False, "corner_radius": 0,
        }))

    def text(key, content, x, y, w, *, size=7.2, bold=False):
        node(key, x, y, w, 10, content, size=size, bold=bold)

    def box(key, title, body, x, y, w, h, *, icon=None, size=7.2):
        node(key, x, y, w, h, box=True)
        indent = 23 if icon else 7
        text(key + "_title", title, x + indent, y + 4, w - indent - 5, size=8.0, bold=True)
        for i, content in enumerate(body):
            text(f"{key}_line_{i+1}", content, x + indent, y + 15 + i * 9.7,
                 w - indent - 5, size=size)
        if icon:
            vectors.append(dict(id=key + "_icon", asset_path=str(ICONS / icon),
                                x=x + 6, y=y + 6, width=13, height=13,
                                fill_color=MUTED, stroke_color=None, stroke_thickness=0))

    def line(key, x1, y1, x2, y2, *, arrow=False):
        if (x1 == x2) == (y1 == y2):
            raise ValueError(f"{key} must contain one nonzero cardinal segment")
        if arrow and abs(x1 - x2) + abs(y1 - y2) < 14:
            raise ValueError(f"{key} has less than 14 pt into the target")
        # OmniGraffle retracts this native tip by 1.55 pt at a 0.75 pt stroke.
        # Extend the shaft so the rendered tip meets the target border.
        if arrow:
            if x1 == x2:
                y2 += copysign(1.55, y2 - y1)
            else:
                x2 += copysign(1.55, x2 - x1)
        lines.append(dict(id=key, points=[dict(x=x1, y=y1), dict(x=x2, y=y2)],
                          line_type="straight", head_type="FilledArrow" if arrow else "",
                          tail_type="", stroke_color=SLATE, stroke_thickness=0.75))

    def down(key, x, y1, y2, *, arrow=True):
        line(key, x, y1, x, y2, arrow=arrow)

    def split(key, source_x, y1, bus_y, y2, x1, x2):
        down(key + "_stem", source_x, y1, bus_y, arrow=False)
        line(key + "_bus", x1, bus_y, x2, bus_y)
        down(key + "_left", x1, bus_y, y2)
        down(key + "_right", x2, bus_y, y2)

    def panel(letter, title, x, y, w):
        text(letter + "_letter", letter, x - 3, y, 13, size=12, bold=True)
        for i, row in enumerate(title.splitlines()):
            text(f"{letter}_heading_{i + 1}", row, x + 13, y + 1 + i * 10,
                 w - 13, size=8.5, bold=True)

    x, w = LEFT, COL
    mid = x + w / 2
    panel("a", "Corpus construction, privacy tiers\n& eligibility screening", x, 4, w)
    box("sources", "Public trainee discourse (Jan 2023–Nov 2026)", [
        "235 structured policy and residency queries",
        "Bilibili, Zhihu and Douyin · 2,360 parent threads",
        "Median 2.0 units/thread (IQR 1.0–10.0)",
    ], x, 27, w, 46, icon="objects/register-book.svg")
    down("sources_to_corpus", mid, 73, 89)
    box("corpus", "Fixed de-identified primary corpus (N = 66,727)", [
        "825 Zhihu essays · 581 FunASR video transcripts",
        "65,321 comments, including 2,872 first-person nested replies",
        "0 units with residual personally identifiable information",
    ], x, 89, w, 46, icon="symbols/video.svg")
    down("corpus_to_privacy", mid, 135, 151)
    box("privacy", "Three-tier privacy governance", [
        "S0  Routine discourse (61,552)",
        "S1  Adverse-event commentary (5,138)",
        "S2  Acute crisis (37), aggregate only, zero quotations",
    ], x, 151, w, 46)
    down("privacy_to_gate", mid, 197, 213)
    box("gate", "Uniform eligibility gate", ["N = 66,727 units screened"], x, 213, w, 26)
    inc_w, gap = 117, 8
    non_x, non_w = x + inc_w + gap, w - inc_w - gap
    inc_mid, non_mid = x + inc_w / 2, non_x + non_w / 2
    split("gate_split", mid, 239, 247, 263, inc_mid, non_mid)
    box("included", "Substantive narratives", [
        "n = 43,838 (65.7%)",
        "Bilibili 40,189 (91.7%)",
        "Zhihu 2,441 (5.6%)",
        "Douyin 1,208 (2.8%)",
        "Pooled Rogan–Gladen 60.4%",
        "95% CI 54.7%–65.2%",
    ], x, 263, inc_w, 76, size=6.55)
    box("nonincluded", "Non-included units", [
        "n = 22,889 (34.3%)",
        "Excluded 21,710",
        "Off-topic 19,094",
        "Promo 1,603 · Didactic 1,013",
        "Unresolved 1,179 (1.8%)",
        "Insufficient context",
    ], non_x, 263, non_w, 76, size=6.55)
    down("included_to_tracks", inc_mid, 339, 355)
    box("tracks", "Stakeholder track breakdown (n = 43,838)", [
        "Explicit resident pathways (n = 4,366, 815 threads, 3,411 authors)",
        "Dual-track master’s 2,824 · Social-recruit 888",
        "Employer-sponsored 351 · Doctoral 303",
        "Other and unstated tracks",
        "Pre-medical 2,815 · Faculty or policy 341 · Public 1,373",
        "Unspecified track 34,943 (79.7%)",
    ], x, 355, w, 77)

    x = RIGHT
    w = WIDTH - RIGHT - 8
    mid = x + w / 2
    panel("b", "Dual-physician benchmark &\nmatched ~30B dense validation", x, 4, w)
    box("benchmark", "Stratified human reference benchmark", [
        "480 units (four modalities, 120 each)",
        "Development (n = 160) and locked test (n = 320)",
        "Two blinded resident physicians (kappa 0.87, AC1 0.94)",
        "Blinded senior-physician adjudication",
        "Tier S2 crisis audit (37 unique units)",
    ], x, 27, w, 68, icon="people/doctor.svg")
    down("benchmark_to_settings", mid, 95, 111)
    box("settings", "Matched ~30B dense open-weights coders", [
        "Local inference with GBNF constraints · Temperature 0.0",
    ], x, 111, w, 28)
    model_w = (w - 10) / 2
    q_mid, g_mid = x + model_w / 2, x + model_w + 10 + model_w / 2
    split("coder_split", mid, 139, 147, 163, q_mid, g_mid)
    box("qwen", "Alibaba Qwen3.8-27B", [
        "27B dense, 8-bit quantization",
        "Uniform primary coder",
        "Primary corpus N = 66,727",
        "Weighted gate AC1 = 0.919",
        "Bounded reasoning for IPW",
        "and audit (n = 29,915)",
        "External corpus N = 3,795",
        "Locked test composite 0.739",
    ], x, 163, model_w, 98, size=6.55)
    box("gemma", "Google Gemma-4-31B-IT", [
        "31B dense, 6-bit quantization",
        "Independent cross-family coder",
        "Primary corpus N = 66,727",
        "External corpus N = 3,795",
        "Weighted gate AC1 = 0.894",
        "Weighted theme F1 = 0.793",
        "Theme micro-F1 = 0.767",
        "Crisis retention 86.5% (32/37)",
    ], x + model_w + 10, 163, model_w, 98, size=6.55)
    down("qwen_to_verification", q_mid, 261, 277)
    down("gemma_to_verification", g_mid, 261, 277)
    box("verification", "Full-corpus cross-family verification (N = 66,727)", [
        "Five-class gate agreement 87.0% (AC1 = 0.853)",
        "Four-track concordance 97.2% when both coders assigned a track",
        "Binary concordance 98.1% (n = 3,181)",
        "Crisis refusals 0.0% across completed calls",
    ], x, 277, w, 60)

    x, w = LEFT, WIDTH - 2 * LEFT
    panel("c", "Four workforce cohorts & convergent synthesis", x, 440, w)
    cohort_w = (w - 3 * 8) / 4
    cohorts = [
        ("explicit", "Explicit four-track cohort", ["n = 4,366"]),
        ("backfill", "Same-author backfill", ["n = 8,224", "Same-year n = 7,514"]),
        ("stage", "Stage-explicit narratives", ["n = 11,099", "Pre-entry 4,731", "In-training or post-training 6,368"]),
        ("external", "Out-of-platform check", ["N = 3,795", "Xiaohongshu, Kuaishou", "and Tieba"]),
    ]
    centers = []
    for i, (key, title, body) in enumerate(cohorts):
        xx = x + i * (cohort_w + 8)
        centers.append(xx + cohort_w / 2)
        box(key, title, body, xx, 455, cohort_w, 47, size=6.8)
        down(key + "_to_bus", centers[-1], 502, 511, arrow=False)
    line("cohort_bus", centers[0], 511, centers[-1], 511)
    down("bus_to_synthesis", WIDTH / 2, 511, 527)
    box("synthesis", "Convergent multivariable & narrative synthesis", [
        "Thread-clustered modified Poisson aPR and logistic aOR (FDR q < .05)",
        "Firth sparse-cell regression · Two-phase IPW (n = 29,915)",
        "Non-Bilibili and long-form sensitivity checks",
        "Centered 4,096-dimensional manifold with block permutation (+0.258, P < .001)",
        "Reverse-search-protected Tier S0 joint display (Table 3)",
    ], x, 527, w, 67)

    return dict(version=1, name="HRH study design and validation",
                canvas_size=dict(width=WIDTH, height=HEIGHT),
                groups=[dict(id="paper", x=0, y=0, width=WIDTH, height=HEIGHT,
                             style=dict(fill_color=WHITE, stroke_color=None, shadow=False))],
                nodes=nodes, free_lines=lines, vectors=vectors, edges=[], images=[])


def write_native_archive(model: dict, target: Path) -> None:
    """Serialize the same model using the earlier OmniGraffle document as a template."""
    source = ROOT / "outputs/figures/fig1_study_architecture/Figure1_Study_Architecture.graffle"
    with ZipFile(source) as archive:
        data = plistlib.loads(archive.read("data.plist"))
    sheet = data["Sheets"][0]
    original = sheet["GraphicsList"]
    icons = {
        Path(g["UserInfo"]["bindcraft.vectorAssetPath"]).name: g
        for g in original if "bindcraft.vectorAssetPath" in g.get("UserInfo", {})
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
        return (r"{\rtf1\ansi\uc1{\fonttbl{\f0 " + font + r";}}"
                r"{\colortbl;\red17\green17\blue17;}"
                rf"\pard\f0\cf1\fs{round(size * 2)}\fsmilli{round(size * 1000)}"
                + (r"\b " if font == "Arial-BoldMT" else " ") + "".join(terms) + "}")

    objects = []
    for item in model["groups"] + model["nodes"]:
        style = item["style"]
        stroke = paint(style["stroke_color"])
        if style["stroke_color"] is not None:
            stroke["Width"] = style["stroke_thickness"]
        text_info = {"Align": 0, "TextAlongPathGlyphAnchor": "center"}
        if item.get("text"):
            text_info["Text"] = rtf(item["text"], style)
        objects.append({
            "Class": "ShapedGraphic", "ID": next(ids),
            "Bounds": bounds(item["x"], item["y"], item["width"], item["height"]),
            "Style": {"fill": paint(style["fill_color"]), "stroke": stroke,
                      "shadow": {"Draws": "NO"}},
            "Text": text_info, "UserInfo": meta(item["id"], "node"),
        })

    for line in model["free_lines"]:
        points = [point(p["x"], p["y"]) for p in line["points"]]
        stroke = {"Color": color(line["stroke_color"]), "Width": line["stroke_thickness"],
                  "Legacy": False}
        if line["head_type"]:
            stroke["HeadArrow"] = line["head_type"]
        objects.append({
            "Class": "LineGraphic", "ID": next(ids), "AllowLabelDrop": False, "Points": points,
            "LogicalPath": {"elements": [dict(element=op, point=pt)
                                         for op, pt in zip(("MOVETO", "LINETO"), points)]},
            "Style": {"fill": {"Draws": "NO"}, "stroke": stroke, "shadow": {"Draws": "NO"}},
            "UserInfo": meta(line["id"], "line"),
        })

    def shift_icon(graphic, x, y, scale, source_x, source_y, fill):
        graphic["ID"] = next(ids)
        if "Bounds" in graphic:
            old_x, old_y, w, h = map(float, re.findall(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?",
                                                     graphic["Bounds"]))
            graphic["Bounds"] = bounds(x + (old_x - source_x) * scale,
                                       y + (old_y - source_y) * scale, w * scale, h * scale)
            graphic["Style"]["fill"] = paint(fill)
        for child in graphic.get("Graphics", []):
            shift_icon(child, x, y, scale, source_x, source_y, fill)

    for item in model["vectors"]:
        graphic = deepcopy(icons[Path(item["asset_path"]).name])
        old = json.loads(graphic["UserInfo"]["bindcraft.vectorBounds"])
        shift_icon(graphic, item["x"], item["y"], item["width"] / old["width"],
                   old["x"], old["y"], item["fill_color"])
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
    """Set the artboard in Illustrator without scaling the vector diagram."""
    script = f"""
    var doc = app.documents.getByName({json.dumps(doc)});
    var board = doc.artboards[0];
    var current = board.artboardRect;
    var midX = (current[0] + current[2]) / 2;
    var midY = (current[1] + current[3]) / 2;
    board.artboardRect = [midX - {WIDTH / 2}, midY + {height / 2},
                          midX + {WIDTH / 2}, midY - {height / 2}];
    """
    adapter = ("from cli_anything.illustrator.backend.mac import MacBackend; "
               "import sys; MacBackend()._osascript(sys.stdin.read(), 30)")
    subprocess.run([str(AI.with_name("python")), "-c", adapter], input=script,
                   text=True, env=ENV, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "submission_package_HRH/figures")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--live-omnigraffle", action="store_true",
                        help="Apply the diagram with live OmniJS when native editing is available")
    parser.add_argument("--qa-dir", type=Path, help="Save the native snapshot and source export here")
    args = parser.parse_args()
    out = args.out_dir.resolve()
    names = [f"Figure_1.{ext}" for ext in ("graffle", "ai", "pdf", "png")]
    if not args.overwrite and any((out / name).exists() for name in names):
        parser.error("Figure 1 already exists. Use --overwrite to replace its four files.")
    out.mkdir(parents=True, exist_ok=True)

    # The AppleScript launch event starts OmniGraffle without foreground activation.
    subprocess.run(["/usr/bin/osascript", "-e",
                    'tell application id "com.omnigroup.OmniGraffle7" to launch'],
                   env=ENV, check=True)
    with tempfile.TemporaryDirectory(prefix="hrh-figure-1-") as temp:
        work = Path(temp)
        graffle, ai, pdf, png = [work / name for name in names]
        raw_pdf, snapshot, model = [work / name for name in ("source.pdf", "inspect.json", "model.json")]
        layout = build_model()
        model.write_text(json.dumps(layout, ensure_ascii=False), encoding="utf-8")
        if not args.live_omnigraffle:
            write_native_archive(layout, graffle)
        else:
            run(OG, "create", "--output", graffle)
        try:
            if args.live_omnigraffle:
                run(OG, "apply", "--document", graffle, "--model", model, "--mode", "replace_owned")
                run(OG, "save", "--document", graffle)
                run(OG, "inspect", "--document", graffle, "--output", snapshot)
            run(OG, "export", "--document", graffle, "--format", "pdf", "--output", raw_pdf)
        finally:
            run(OG, "close", "--document", graffle)
            if args.qa_dir:
                args.qa_dir.mkdir(parents=True, exist_ok=True)
                for artifact in (model, snapshot, raw_pdf, graffle):
                    if artifact.exists():
                        shutil.copy2(artifact, args.qa_dir / artifact.name)

        opened = run(AI, "doc", "open", raw_pdf)["result"]
        doc = opened["name"]
        try:
            set_print_artboard(doc, HEIGHT)
            run(AI, "doc", "save-as", ai, "--doc", doc)
            doc = ai.name
            run(AI, "export", "pdf", pdf, "--doc", doc, "--no-editability")
            run(AI, "export", "png", png, "--doc", doc, "--dpi", "300")
            subprocess.run(["/usr/bin/sips", "--setProperty", "dpiWidth", "300",
                            "--setProperty", "dpiHeight", "300", str(png)],
                           env=ENV, check=True, stdout=subprocess.DEVNULL)
        finally:
            run(AI, "doc", "close", "--doc", doc, "--discard-changes")
        for name in names:
            shutil.copy2(work / name, out / name)
            print(out / name)


if __name__ == "__main__":
    main()
