"""Deck for the 2026-11-13 weekly check-in: not a findings report, a plan
to share with the room. Six slides, deliberately plain (eyebrow + title +
a short bullet list each, no card grids or tables) per Alex's explicit
request to keep this one simple, unlike make_confusion_matrix_report_deck.py.

Covers: what the 2026-10-16 live demo already showed, two candidate
directions to discuss with the partner org (confusion-neuron targeting,
already backed by real numbers; reflection/background-noise targeting,
still an open idea with an honestly-flagged methodological gap), and a
short list of other directions for open discussion.

Visual constants (NAVY/ORANGE/BG/WHITE/BORDER/MUTED/TEXT, FONT) are
redefined here rather than imported, per this project's convention of
each presentation script staying self-contained.

Presentation prep, not a project stage -- no TDD.

Usage:
    uv run --with python-pptx python members/alex_wu/private/make_weekly_checkin_deck.py
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

NAVY = RGBColor(0x0F, 0x2A, 0x55)
ORANGE = RGBColor(0xF2, 0x67, 0x22)
BG = RGBColor(0xEE, 0xF1, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xDD, 0xE2, 0xEC)
MUTED = RGBColor(0x7C, 0x87, 0x9B)
TEXT = RGBColor(0x24, 0x33, 0x52)

FONT = "IBM Plex Sans"
OUTPUT_PATH = Path(__file__).parent / "demo-output" / "weekly-checkin.pptx"
MARGIN = Inches(0.7)
FOOTER = "Alex Wu · Weekly Check-in · Nov 13"


def set_background(slide, color: RGBColor) -> None:
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color


def add_textbox(slide, left, top, width, height, text, *, size, color, bold=False, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = size
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = FONT
    return box


def add_footer(slide, prs, text: str) -> None:
    add_textbox(
        slide, MARGIN, prs.slide_height - Inches(0.55), prs.slide_width - 2 * MARGIN, Inches(0.35),
        text, size=Pt(10), color=MUTED,
    )


def add_bullets(slide, left, top, width, height, lines, *, size, color) -> None:
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(16)
        run = p.add_run()
        run.text = f"•  {line}"
        run.font.size = size
        run.font.color.rgb = color
        run.font.name = FONT


def new_slide(prs: Presentation, eyebrow: str, title: str):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, BG)
    accent = slide.shapes.add_shape(1, MARGIN, Inches(0.55), Inches(0.5), Inches(0.08))
    accent.fill.solid()
    accent.fill.fore_color.rgb = ORANGE
    accent.line.fill.background()
    accent.shadow.inherit = False
    add_textbox(slide, MARGIN, Inches(0.75), prs.slide_width - 2 * MARGIN, Inches(0.35), eyebrow, size=Pt(13), color=ORANGE, bold=True)
    add_textbox(slide, MARGIN, Inches(1.1), prs.slide_width - 2 * MARGIN, Inches(0.9), title, size=Pt(28), color=NAVY, bold=True)
    add_footer(slide, prs, FOOTER)
    return slide


def build_demo_origin_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "DEMO ORIGIN", "A Tool for Diagnosing and Testing a Model's Decisions")
    add_bullets(
        slide, MARGIN, Inches(2.3), prs.slide_width - 2 * MARGIN, Inches(4.0),
        [
            "On 2026-10-16, a single-photo demo did three things: ranked which neurons most drove a "
            "classification, closed those neurons to test the effect on the answer and its confidence, "
            "and compared the model's own stated reasoning against the neurons actually driving it.",
            "In one sweep test, closing neurons on a crack photo flipped the classification from crack "
            "to dent, and the model's own explanation changed along with it.",
            "Goal for this report: grow this single-photo demo into a reusable internal diagnostic tool.",
        ],
        size=Pt(16), color=TEXT,
    )


def build_idea_one_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "IDEA 1, FOR DISCUSSION", "Can We Target a Specific Confusion?")
    add_bullets(
        slide, MARGIN, Inches(2.3), prs.slide_width - 2 * MARGIN, Inches(4.0),
        [
            "Is there a specific class that gets systematically mistaken for another specific class?",
            "If so, can closing or suppressing a small set of neurons raise accuracy on that pair, "
            "without costing accuracy on the other classes?",
        ],
        size=Pt(18), color=TEXT,
    )


def build_evidence_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "WHAT WE FOUND", "crack Is Mistaken for dent, and It's Not Random")
    add_bullets(
        slide, MARGIN, Inches(2.3), prs.slide_width - 2 * MARGIN, Inches(4.2),
        [
            "Confusion matrix on 390 images, no neurons touched: crack is mistaken for dent 35.4% of "
            "the time, the sharpest one-directional confusion of the six classes.",
            "Neuron probe on 35 crack images (13 baseline-correct): closing specific neurons put dent "
            "ahead of crack in 46% of cases (6/13). A same-size random neuron set did this 0/30 times.",
            "The same neuron, 7140, is part of the closed set in all 6 flipped images, not a different "
            "neuron each time.",
        ],
        size=Pt(16), color=TEXT,
    )


def build_idea_two_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "IDEA 2, FOR DISCUSSION", "Can We Target Reflection or Background Noise?")
    add_bullets(
        slide, MARGIN, Inches(2.3), prs.slide_width - 2 * MARGIN, Inches(4.0),
        [
            "Could the model be swayed by cues unrelated to the damage itself, like reflections or a "
            "busy background?",
            "If neurons sensitive to those cues exist, closing them might reduce that distraction and "
            "keep the model focused on the real damage signal.",
        ],
        size=Pt(18), color=TEXT,
    )


def build_approach_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "HOW WE MIGHT APPROACH IT", "Candidate Methods, Still Early")
    add_bullets(
        slide, MARGIN, Inches(2.3), prs.slide_width - 2 * MARGIN, Inches(3.6),
        [
            "Add a synthetic reflection or noise patch to the background at a known location and "
            "strength, and watch which neurons react.",
            "Group images by overall glare or clutter instead of guessing what one pixel region means, "
            "and compare accuracy and neuron activity between groups.",
            "Check whether CarDD has the same damage photographed under different lighting or angles, "
            "and compare directly if it does.",
            "Read the vision encoder's attention weights directly. No existing tool extracts this; it "
            "would be new infrastructure, not a reuse of what exists.",
        ],
        size=Pt(15), color=TEXT,
    )
    add_textbox(
        slide, MARGIN, Inches(6.3), prs.slide_width - 2 * MARGIN, Inches(0.8),
        "Masking everything outside the damage box and calling it “background noise” assumes "
        "too much -- that box can hold car body, sky, or pavement just as easily.",
        size=Pt(12), color=MUTED,
    )


def build_open_directions_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "OTHER DIRECTIONS", "Open to the Room")
    add_bullets(
        slide, MARGIN, Inches(2.3), prs.slide_width - 2 * MARGIN, Inches(4.2),
        [
            "A continuous suppression dial, trading accuracy between classes, instead of today's "
            "on/off switch.",
            "Self-explanation audit: comparing what the model says drove its answer against what "
            "actually did. A first demo already exists.",
            "Mislabeled-data detection: if closing stable neurons flips an image to a more plausible "
            "label than its original one, that may flag a labeling error.",
            "Model compression and version-to-version regression checks, for deployment-facing use.",
        ],
        size=Pt(15.5), color=TEXT,
    )


def main() -> int:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    build_demo_origin_slide(prs)
    build_idea_one_slide(prs)
    build_evidence_slide(prs)
    build_idea_two_slide(prs)
    build_approach_slide(prs)
    build_open_directions_slide(prs)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT_PATH)
    print(f"saved {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
