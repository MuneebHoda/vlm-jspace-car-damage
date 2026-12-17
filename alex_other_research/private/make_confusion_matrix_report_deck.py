"""Deck for the confusion-matrix investigation and the neuron-intervention
tool concept, covering 2026-11-12-confusion-matrix-findings-and-tool-concept.md
in slide form. Meant for an open discussion, not a finished pitch: several
slides end on a named open question instead of a verdict, because the
decisions they raise (which class pair to chase next, whether to build the
continuous suppression dial now, how to split the 8-minute demo) are ones
Alex wants to settle with the room, not ones already settled.

Visual vocabulary is copied directly from make_progress_summary_deck.py
(same eyebrow + orange accent bar + title pattern, same part dividers,
same compare-card and hero-card shapes, same closing-slide shape) rather
than invented here, per this project's convention of each presentation
script staying self-contained -- color/font constants and shape helpers
are redefined below, not imported.

Presentation prep, not a project stage -- no TDD.

Usage:
    uv run --with python-pptx python alex_other_research/private/make_confusion_matrix_report_deck.py
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

NAVY = RGBColor(0x0F, 0x2A, 0x55)
ORANGE = RGBColor(0xF2, 0x67, 0x22)
BG = RGBColor(0xEE, 0xF1, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xDD, 0xE2, 0xEC)
MUTED = RGBColor(0x7C, 0x87, 0x9B)
TEXT = RGBColor(0x24, 0x33, 0x52)

FONT = "IBM Plex Sans"
OUTPUT_PATH = Path(__file__).parent / "demo-output" / "confusion-matrix-report.pptx"
MARGIN = Inches(0.6)
FOOTER = "Alex Wu · Confusion Matrix & Tool Concept · Nov 12"


# ---------------------------------------------------------------------------
# Shared low-level helpers (same shapes as make_progress_summary_deck.py)


def set_background(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_textbox(
    slide, left, top, width, height, text, *, size, color, bold=False, align=PP_ALIGN.LEFT
):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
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
        slide,
        MARGIN,
        prs.slide_height - Inches(0.4),
        Inches(10.0),
        Inches(0.3),
        text,
        size=Pt(11),
        color=MUTED,
    )


def new_slide(prs: Presentation, eyebrow: str, title: str):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, BG)
    usable_width = prs.slide_width - 2 * MARGIN
    add_textbox(
        slide,
        MARGIN,
        Inches(0.35),
        usable_width,
        Inches(0.35),
        eyebrow,
        size=Pt(12),
        color=ORANGE,
        bold=True,
    )
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, MARGIN, Inches(0.72), Inches(0.5), Inches(0.05)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = ORANGE
    bar.line.fill.background()
    bar.shadow.inherit = False
    add_textbox(
        slide,
        MARGIN,
        Inches(0.82),
        usable_width,
        Inches(0.7),
        title,
        size=Pt(26),
        color=NAVY,
        bold=True,
    )
    add_footer(slide, prs, FOOTER)
    return slide


def new_part_divider(prs: Presentation, part_label: str, title: str):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, NAVY)
    add_textbox(
        slide,
        Inches(0.9),
        Inches(3.0),
        Inches(10.0),
        Inches(0.4),
        part_label,
        size=Pt(14),
        color=ORANGE,
        bold=True,
    )
    add_textbox(
        slide,
        Inches(0.9),
        Inches(3.4),
        Inches(11.0),
        Inches(1.0),
        title,
        size=Pt(32),
        color=WHITE,
        bold=True,
    )
    return slide


def build_boxed_note(
    slide, prs, label: str, lines: list[str], *, top=Inches(5.5), height=Inches(1.6)
) -> None:
    """Same bordered-box shape as make_progress_summary_deck.py's NEXT STEP
    box, generalized to take a label and multiple lines -- used here for
    both "NEXT STEP" and "OPEN QUESTION" style callouts."""
    usable_width = prs.slide_width - 2 * MARGIN
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, MARGIN, top, usable_width, height)
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = ORANGE
    box.line.width = Pt(1.5)
    box.shadow.inherit = False
    add_textbox(
        slide,
        MARGIN + Inches(0.3),
        top + Inches(0.15),
        Inches(4.0),
        Inches(0.35),
        label,
        size=Pt(13),
        color=ORANGE,
        bold=True,
    )
    text_box = slide.shapes.add_textbox(
        MARGIN + Inches(0.3), top + Inches(0.55), usable_width - Inches(0.6), height - Inches(0.75)
    )
    tf = text_box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(6)
        run = p.add_run()
        run.text = line if len(lines) == 1 else f"•  {line}"
        run.font.size = Pt(13.5)
        run.font.color.rgb = TEXT
        run.font.name = FONT


def add_bullets(slide, left, top, width, height, lines, *, size, color) -> None:
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        run = p.add_run()
        run.text = f"•  {line}"
        run.font.size = size
        run.font.color.rgb = color
        run.font.name = FONT


def build_compare_card(slide, left, top, width, height, title, worse, better, verdict) -> None:
    frame = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    frame.adjustments[0] = 0.06
    frame.fill.solid()
    frame.fill.fore_color.rgb = WHITE
    frame.line.color.rgb = BORDER
    frame.line.width = Pt(1)
    frame.shadow.inherit = False

    pad = Inches(0.3)
    add_textbox(
        slide,
        left + pad,
        top + pad,
        width - 2 * pad,
        Inches(0.35),
        title,
        size=Pt(14),
        color=ORANGE,
        bold=True,
    )

    half = (width - 2 * pad) / 2
    worse_label, worse_value = worse
    better_label, better_value = better
    add_textbox(
        slide,
        left + pad,
        top + Inches(0.85),
        half,
        Inches(0.3),
        worse_label,
        size=Pt(12),
        color=MUTED,
    )
    add_textbox(
        slide,
        left + pad,
        top + Inches(1.15),
        half,
        Inches(0.8),
        worse_value,
        size=Pt(30),
        color=MUTED,
    )
    add_textbox(
        slide,
        left + pad + half,
        top + Inches(0.85),
        half,
        Inches(0.3),
        better_label,
        size=Pt(12),
        color=MUTED,
    )
    add_textbox(
        slide,
        left + pad + half,
        top + Inches(1.1),
        half,
        Inches(0.85),
        better_value,
        size=Pt(36),
        color=NAVY,
        bold=True,
    )

    add_textbox(
        slide,
        left + pad,
        top + height - Inches(0.9),
        width - 2 * pad,
        Inches(0.75),
        verdict,
        size=Pt(12.5),
        color=TEXT,
    )


def build_hero_card(slide, left, top, width, height, number, caption) -> None:
    frame = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    frame.adjustments[0] = 0.06
    frame.fill.solid()
    frame.fill.fore_color.rgb = WHITE
    frame.line.color.rgb = BORDER
    frame.line.width = Pt(1)
    frame.shadow.inherit = False
    add_textbox(
        slide,
        left,
        top + Inches(0.6),
        width,
        Inches(0.75),
        number,
        size=Pt(36),
        color=NAVY,
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    cap_box = slide.shapes.add_textbox(
        left + Inches(0.3), top + Inches(1.4), width - Inches(0.6), Inches(1.0)
    )
    tf = cap_box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(caption.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = line
        run.font.size = Pt(12)
        run.font.color.rgb = MUTED
        run.font.name = FONT


def build_class_card(
    slide, left, top, width, height, class_name, pct_text, *, flagged: bool
) -> None:
    frame = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    frame.adjustments[0] = 0.1
    frame.fill.solid()
    frame.fill.fore_color.rgb = WHITE
    frame.line.color.rgb = ORANGE if flagged else BORDER
    frame.line.width = Pt(1.5) if flagged else Pt(1)
    frame.shadow.inherit = False
    add_textbox(
        slide,
        left,
        top + Inches(0.2),
        width,
        Inches(0.3),
        class_name,
        size=Pt(11),
        color=MUTED,
        align=PP_ALIGN.CENTER,
    )
    add_textbox(
        slide,
        left,
        top + Inches(0.55),
        width,
        Inches(0.6),
        pct_text,
        size=Pt(24),
        color=ORANGE if flagged else NAVY,
        bold=True,
        align=PP_ALIGN.CENTER,
    )


def add_table(prs, slide, left, top, width, height, rows: list[list[str]]) -> None:
    n_rows, n_cols = len(rows), len(rows[0])
    graphic_frame = slide.shapes.add_table(n_rows, n_cols, left, top, width, height)
    table = graphic_frame.table
    for r, row in enumerate(rows):
        for c, cell_text in enumerate(row):
            cell = table.cell(r, c)
            cell.text = cell_text
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r == 0 else WHITE
            tf = cell.text_frame
            tf.word_wrap = True
            for p in tf.paragraphs:
                p.alignment = PP_ALIGN.LEFT if c == 1 else PP_ALIGN.CENTER
                for run in p.runs:
                    run.font.name = FONT
                    run.font.size = Pt(13 if r == 0 else 12.5)
                    run.font.bold = r == 0
                    run.font.color.rgb = WHITE if r == 0 else TEXT


# ---------------------------------------------------------------------------
# Title slide

THREADS = [
    (
        "01",
        "Is There a Real Confusion Pattern?",
        "Before chasing a neuron-level mechanism, we checked whether the model systematically mixes up specific "
        "damage pairs at all, using 390 images and no ablation.",
    ),
    (
        "02",
        "Where Could the Neuron Tool Go Next?",
        "Application ideas for the ablate/suppress/enhance tool, a sketch of what the site could grow into, and a "
        "draft 8-minute live-demo structure.",
    ),
]


def build_title_slide(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, BG)
    add_textbox(
        slide,
        MARGIN,
        Inches(0.35),
        Inches(10.0),
        Inches(0.35),
        "DISCUSSION DRAFT",
        size=Pt(12),
        color=ORANGE,
        bold=True,
    )
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, MARGIN, Inches(0.72), Inches(0.5), Inches(0.05)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = ORANGE
    bar.line.fill.background()
    bar.shadow.inherit = False
    add_textbox(
        slide,
        MARGIN,
        Inches(0.82),
        Inches(12.0),
        Inches(0.9),
        "Two Threads",
        size=Pt(32),
        color=NAVY,
        bold=True,
    )

    top = Inches(2.1)
    for number, heading, body in THREADS:
        add_textbox(
            slide, MARGIN, top, Inches(1.3), Inches(0.9), number, size=Pt(36), color=NAVY, bold=True
        )
        add_textbox(
            slide,
            Inches(2.0),
            top + Inches(0.05),
            Inches(10.3),
            Inches(0.5),
            heading,
            size=Pt(18),
            color=NAVY,
            bold=True,
        )
        add_textbox(
            slide,
            Inches(2.0),
            top + Inches(0.55),
            Inches(10.3),
            Inches(0.9),
            body,
            size=Pt(13),
            color=TEXT,
        )
        line = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, MARGIN, top + Inches(1.65), Inches(12.1), Pt(1)
        )
        line.fill.solid()
        line.fill.fore_color.rgb = BORDER
        line.line.fill.background()
        line.shadow.inherit = False
        top += Inches(1.9)

    add_footer(slide, prs, FOOTER)


# ---------------------------------------------------------------------------
# PART ONE: confusion matrix


def build_background_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "PART ONE", "A Flip Seen Once. Real Pattern, or One Photo?")
    usable_width = prs.slide_width - 2 * MARGIN
    add_bullets(
        slide,
        MARGIN,
        Inches(1.6),
        usable_width,
        Inches(2.2),
        [
            "2026-10-16 demo: closing a handful of neurons on one crack photo flipped the model's answer to dent.",
            "That happened on one photo, one time. It does not yet say whether this is a real, repeatable pattern.",
            "Before chasing a neuron-level mechanism for any specific pair, we checked whether a systematic "
            "confusion pattern exists at all, using the untouched model and no ablation.",
        ],
        size=Pt(15),
        color=TEXT,
    )
    build_boxed_note(
        slide,
        prs,
        "QUESTION FOR THIS SECTION",
        ["Is crack/dent the real pair to chase, or did we just happen to notice it first?"],
    )


METHOD_STEPS = [
    (
        "1",
        "Ask a forced six-way choice question: all six class names are listed in the prompt, and the model is "
        "told to answer with exactly one of them.",
    ),
    (
        "2",
        "Score the answer by teacher-forced log-probability, comparing the six known class-name token "
        "sequences, not by reading generated text.",
    ),
    ("3", "Take the highest-scoring class as the prediction and compare it to the real label."),
    (
        "4",
        "390 images, 65 per class, drawn from train/validation/test combined. No neuron selection involved, "
        "so there is no leakage concern in testing on more images than the original held-out set.",
    ),
]


def build_method_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "PART ONE", "Method: A Forced Six-Way Choice")
    usable_width = prs.slide_width - 2 * MARGIN
    gap = Inches(0.25)
    card_width = (usable_width - 3 * gap) / 4
    top = Inches(1.7)
    height = Inches(3.3)
    for i, (number, text) in enumerate(METHOD_STEPS):
        left = MARGIN + i * (card_width + gap)
        frame = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, card_width, height)
        frame.adjustments[0] = 0.08
        frame.fill.solid()
        frame.fill.fore_color.rgb = WHITE
        frame.line.color.rgb = BORDER
        frame.line.width = Pt(1)
        frame.shadow.inherit = False
        badge = slide.shapes.add_shape(
            MSO_SHAPE.OVAL, left + Inches(0.2), top + Inches(0.2), Inches(0.4), Inches(0.4)
        )
        badge.fill.solid()
        badge.fill.fore_color.rgb = ORANGE
        badge.line.fill.background()
        badge.shadow.inherit = False
        btf = badge.text_frame
        btf.vertical_anchor = MSO_ANCHOR.MIDDLE
        bp = btf.paragraphs[0]
        bp.alignment = PP_ALIGN.CENTER
        brun = bp.add_run()
        brun.text = number
        brun.font.size = Pt(16)
        brun.font.bold = True
        brun.font.color.rgb = WHITE
        brun.font.name = FONT
        add_textbox(
            slide,
            left + Inches(0.2),
            top + Inches(0.75),
            card_width - Inches(0.4),
            height - Inches(0.95),
            text,
            size=Pt(12),
            color=TEXT,
        )
    add_textbox(
        slide,
        MARGIN,
        top + height + Inches(0.25),
        usable_width,
        Inches(0.5),
        "Same method pruning_validation_v2.py already uses for its accuracy numbers, so results are directly comparable.",
        size=Pt(13),
        color=TEXT,
        bold=True,
    )


ACCURACY_ROW = [
    ("crack", "44.6%", True),
    ("dent", "83.1%", False),
    ("glass shatter", "100%", False),
    ("lamp broken", "10.8%", True),
    ("scratch", "78.5%", False),
    ("tire flat", "93.8%", False),
]


def build_accuracy_overview_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "PART ONE", "Six Classes, One Untouched Model")
    usable_width = prs.slide_width - 2 * MARGIN
    gap = Inches(0.25)
    card_width = (usable_width - 5 * gap) / 6
    top = Inches(1.8)
    height = Inches(1.6)
    for i, (name, pct, flagged) in enumerate(ACCURACY_ROW):
        left = MARGIN + i * (card_width + gap)
        build_class_card(slide, left, top, card_width, height, name, pct, flagged=flagged)
    add_textbox(
        slide,
        MARGIN,
        top + height + Inches(0.4),
        usable_width,
        Inches(0.5),
        "Overall accuracy: 68.5% (267/390). The two flagged classes drive most of the error.",
        size=Pt(15),
        color=TEXT,
        bold=True,
    )
    add_textbox(
        slide,
        MARGIN,
        top + height + Inches(1.0),
        usable_width,
        Inches(0.6),
        "Matches the direction of the earlier 15-image/class held-out result (crack 0.4, lamp broken 0.0) -- "
        "the larger sample confirms it was not a small-sample fluke.",
        size=Pt(12.5),
        color=MUTED,
    )


def build_crack_dent_slide(prs: Presentation) -> None:
    slide = new_slide(
        prs, "PART ONE, KEY FINDING", "crack Is Mistaken for dent. Not the Other Way."
    )
    usable_width = prs.slide_width - 2 * MARGIN
    card_width = Inches(7.5)
    left = MARGIN + (usable_width - card_width) / 2
    build_compare_card(
        slide,
        left,
        Inches(1.8),
        card_width,
        Inches(3.0),
        "crack, TRUE LABEL (n=65)",
        ("correct (crack)", "44.6%"),
        ("mistaken for dent", "35.4%"),
        "dent is mistaken for crack 0% of the time. The confusion runs one direction only, matching what the "
        "2026-10-16 demo showed on a single photo.",
    )


def build_lamp_glass_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "PART ONE, KEY FINDING", "lamp broken Is Worse, and Bigger")
    usable_width = prs.slide_width - 2 * MARGIN
    card_width = Inches(7.5)
    left = MARGIN + (usable_width - card_width) / 2
    build_compare_card(
        slide,
        left,
        Inches(1.8),
        card_width,
        Inches(3.0),
        "lamp broken, TRUE LABEL (n=65)",
        ("correct (lamp broken)", "10.8%"),
        ("mistaken for glass shatter", "44.6%"),
        "Worst accuracy of the six classes, and a bigger effect size than crack/dent. The matching neuron-level "
        "probe script does not exist yet.",
    )


def build_cross_check_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "PART ONE, VALIDATION", "Same Pattern, Measured a Second Way")
    usable_width = prs.slide_width - 2 * MARGIN
    gap = Inches(0.3)
    card_width = (usable_width - 2 * gap) / 3
    top = Inches(1.7)
    height = Inches(2.1)
    build_hero_card(
        slide,
        MARGIN,
        top,
        card_width,
        height,
        "97.7%",
        "agreement with teacher-forced,\nsame 390 images",
    )
    build_hero_card(
        slide,
        MARGIN + card_width + gap,
        top,
        card_width,
        height,
        "0 / 390",
        "images where the model's\nanswer did not parse",
    )
    build_hero_card(
        slide,
        MARGIN + 2 * (card_width + gap),
        top,
        card_width,
        height,
        "37 min",
        "real generation vs. 3.56 hours\nfor teacher-forced",
    )
    add_textbox(
        slide,
        MARGIN,
        top + height + Inches(0.4),
        usable_width,
        Inches(1.3),
        "Re-answered the same 390 images by letting the model actually generate text, instead of comparing six "
        "candidate answers. Both headline findings reproduce: crack to dent at 32.3% (was 35.4%), lamp broken "
        "to glass shatter at 46.2% (was 44.6%), lamp broken accuracy still 10.8% either way. The forced-choice "
        "method is not distorting the model's real answer.",
        size=Pt(13.5),
        color=TEXT,
    )


def build_neuron_probe_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "PART ONE, KEY FINDING", "Targeted Neurons Beat Random Ones, 46% to 0%")
    usable_width = prs.slide_width - 2 * MARGIN
    gap = Inches(0.3)
    card_width = (usable_width - 2 * gap) / 3
    top = Inches(1.7)
    height = Inches(2.0)
    build_hero_card(
        slide,
        MARGIN,
        top,
        card_width,
        height,
        "6 / 13",
        "testable crack images where\nclosing specific neurons flipped crack to dent",
    )
    build_hero_card(
        slide,
        MARGIN + card_width + gap,
        top,
        card_width,
        height,
        "0 / 30",
        "same-size random neuron sets\nthat caused the same flip",
    )
    build_hero_card(
        slide,
        MARGIN + 2 * (card_width + gap),
        top,
        card_width,
        height,
        "1-8",
        "neurons needed to flip,\nmedian around 2-3",
    )
    add_textbox(
        slide,
        MARGIN,
        top + height + Inches(0.3),
        usable_width,
        Inches(1.8),
        "For each crack image the model already classified correctly, a live gradient ranking picked the 20 "
        "neurons most tied to crack, then closed the ones helping crack more than dent, one at a time, until "
        "dent overtook crack. 6 of 13 testable images flipped this way, 5 confirmed dent as the true winner "
        "across all six classes. A same-size random neuron set never produced the same flip, in 30 tries. "
        "7 of the 13 images never flipped even with every candidate neuron closed, so this is real but not "
        "universal.",
        size=Pt(13),
        color=TEXT,
    )


def build_shared_neuron_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "PART ONE, KEY FINDING", "One Neuron Shows Up in Every Single Image")
    usable_width = prs.slide_width - 2 * MARGIN
    gap = Inches(0.3)
    card_width = (usable_width - 2 * gap) / 3
    top = Inches(1.7)
    height = Inches(2.0)
    build_hero_card(
        slide,
        MARGIN,
        top,
        card_width,
        height,
        "5",
        "neurons in the crack-promoting\nlist of all 6 flipped images",
    )
    build_hero_card(
        slide,
        MARGIN + card_width + gap,
        top,
        card_width,
        height,
        "6 / 6",
        "images where neuron 7140\nhad to be closed to flip",
    )
    build_hero_card(
        slide,
        MARGIN + 2 * (card_width + gap),
        top,
        card_width,
        height,
        "k = 1",
        "one image flips from\nneuron 7140 alone",
    )
    add_textbox(
        slide,
        MARGIN,
        top + height + Inches(0.3),
        usable_width,
        Inches(2.0),
        "Comparing the crack-promoting neuron lists across all 6 flipped images, neurons 7140, 260, 2098, "
        "2580, and 6366 appear in every single one, and 9470 in 5 of 6. Neuron 7140 is the strongest "
        "crack-promoting candidate in every image, and is part of the exact neuron set closed to cause the "
        "flip in all 6 cases. One image (train:2565) flips on its own, with no other neuron closed. In 5 of "
        "6 images, closing neuron 7140 both weakens crack and strengthens dent at the same time, the "
        "asymmetric pattern a real confusion neuron should show. The same small neuron set gets reused across "
        "all 6 images.",
        size=Pt(13),
        color=TEXT,
    )


def build_open_question_part1_slide(prs: Presentation) -> None:
    slide = new_slide(
        prs, "PART ONE, FOR DISCUSSION", "Same Probe for lamp broken / glass shatter?"
    )
    usable_width = prs.slide_width - 2 * MARGIN
    gap = Inches(0.4)
    card_width = (usable_width - gap) / 2
    top = Inches(1.8)
    height = Inches(2.6)

    def option_card(left, title, lines):
        frame = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, card_width, height)
        frame.adjustments[0] = 0.06
        frame.fill.solid()
        frame.fill.fore_color.rgb = WHITE
        frame.line.color.rgb = BORDER
        frame.line.width = Pt(1)
        frame.shadow.inherit = False
        add_textbox(
            slide,
            left + Inches(0.3),
            top + Inches(0.25),
            card_width - Inches(0.6),
            Inches(0.4),
            title,
            size=Pt(16),
            color=NAVY,
            bold=True,
        )
        add_bullets(
            slide,
            left + Inches(0.3),
            top + Inches(0.85),
            card_width - Inches(0.6),
            height - Inches(1.1),
            lines,
            size=Pt(13),
            color=TEXT,
        )

    option_card(
        MARGIN,
        "crack / dent",
        [
            "Done. 46% targeted vs. 0% random control, and the same neuron (7140) drives the flip in all 6 cases.",
            "Next: check whether 7140 overlaps with the stage3f 72-neuron union, or is a separate circuit.",
        ],
    )
    option_card(
        MARGIN + card_width + gap,
        "lamp broken / glass shatter",
        [
            "Confirmed in the confusion matrix, bigger effect size than crack/dent.",
            "Baseline accuracy is only 10.8%, so the held-out set gives almost no testable images without a redesign.",
        ],
    )
    build_boxed_note(
        slide,
        prs,
        "OPEN QUESTION",
        [
            "Widen the pool and accept a thin sample, or reframe the question for lamp broken entirely? This is the call we want to make with the room today."
        ],
    )


# ---------------------------------------------------------------------------
# PART TWO: tool concept


APPLICATIONS = [
    "Confusion-neuron diagnosis -- crack/dent confirmed, targeted neurons beat random control 46% to 0%.",
    "Trade-off rebalancing dial -- concept only, needs continuous strength, not just on/off.",
    "Self-explanation audit -- stated reasoning vs. measured cause, demo 3 already exists.",
    "Mislabeled-data detection, model-version regression checks -- not yet tried.",
]

DESIGN_IDEAS = [
    "Overview page: six classes, key numbers and a thumbnail each, as the entry point.",
    "A confusion-matrix tab: click a cell to jump into that pair's investigation.",
    "Continuous suppression slider, replacing the current on/off switch.",
    "Auto random-baseline comparison on every manual test, no extra setup.",
]


def build_applications_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "PART TWO", "Where the Tool Could Go Next")
    usable_width = prs.slide_width - 2 * MARGIN
    gap = Inches(0.4)
    col_width = (usable_width - gap) / 2
    add_textbox(
        slide,
        MARGIN,
        Inches(1.5),
        col_width,
        Inches(0.35),
        "APPLICATION IDEAS",
        size=Pt(13),
        color=ORANGE,
        bold=True,
    )
    add_bullets(
        slide, MARGIN, Inches(1.95), col_width, Inches(3.5), APPLICATIONS, size=Pt(13.5), color=TEXT
    )
    add_textbox(
        slide,
        MARGIN + col_width + gap,
        Inches(1.5),
        col_width,
        Inches(0.35),
        "SITE DESIGN DIRECTIONS",
        size=Pt(13),
        color=ORANGE,
        bold=True,
    )
    add_bullets(
        slide,
        MARGIN + col_width + gap,
        Inches(1.95),
        col_width,
        Inches(3.5),
        DESIGN_IDEAS,
        size=Pt(13.5),
        color=TEXT,
    )
    build_boxed_note(
        slide,
        prs,
        "OPEN QUESTION",
        ["Which of these is actually useful to CCC's own internal workflow? We don't know yet."],
        top=Inches(5.9),
        height=Inches(1.2),
    )


DEMO_SCHEDULE = [
    ["TIME", "SEGMENT", "CONTENT"],
    [
        "1 min",
        "Open",
        "Position the tool: find the neurons driving a decision, then close or soften them to test it.",
    ],
    [
        "3 min",
        "Live demo",
        "Close neurons, watch probabilities flip, narrated as a diagnostic workflow.",
    ],
    ["3 min", "Three uses", "Confusion diagnosis, trade-off rebalancing, self-explanation audit."],
    ["1 min", "Close", "What's still being verified, and where this goes next."],
]


def build_demo_plan_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "PART TWO", "Live Demo Draft: 8 Minutes")
    usable_width = prs.slide_width - 2 * MARGIN
    add_table(prs, slide, MARGIN, Inches(1.7), usable_width, Inches(3.2), DEMO_SCHEDULE)
    build_boxed_note(
        slide,
        prs,
        "OPEN QUESTION",
        ["Does this split match what you want the room to walk away remembering?"],
        top=Inches(5.4),
        height=Inches(1.3),
    )


# ---------------------------------------------------------------------------
# Closing slide

CLOSING_BULLETS = [
    "crack is mistaken for dent in a real, repeatable, one-directional pattern, confirmed on 390 images.",
    "lamp broken is mistaken for glass shatter even more, and has the worst accuracy of the six classes.",
    "The measurement method matches pruning_validation_v2.py's, and the larger sample reproduces its earlier "
    "per-class accuracy numbers.",
    "Cross-checked against real generation on the same 390 images: 97.7% agreement, both findings reproduce.",
    "Closing specific neurons flips crack to dent far more often than closing a random same-size set, "
    "46% against 0%, though not on every image.",
    "The same neuron, 7140, is part of the closed set in all 6 images that flip, with a consistent "
    "asymmetric effect on crack and dent.",
]


def build_closing_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "WHERE THIS LEAVES US", "Four Real Findings, Three Open Questions")
    usable_width = prs.slide_width - 2 * MARGIN
    add_bullets(
        slide,
        MARGIN,
        Inches(1.6),
        usable_width,
        Inches(2.2),
        CLOSING_BULLETS,
        size=Pt(14.5),
        color=TEXT,
    )
    build_boxed_note(
        slide,
        prs,
        "OPEN QUESTIONS FOR TODAY",
        [
            "lamp broken/glass shatter: widen the pool and accept a thinner sample, or reframe the question entirely?",
            "Build the continuous suppression dial now, or wait until a confirmed use case needs it?",
            "Does the 8-minute demo split match what the room wants to see?",
        ],
        top=Inches(4.3),
        height=Inches(2.1),
    )


# ---------------------------------------------------------------------------


def main() -> int:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    build_title_slide(prs)

    new_part_divider(prs, "PART ONE", "Is There a Real Confusion Pattern?")
    build_background_slide(prs)
    build_method_slide(prs)
    build_accuracy_overview_slide(prs)
    build_crack_dent_slide(prs)
    build_lamp_glass_slide(prs)
    build_cross_check_slide(prs)
    build_neuron_probe_slide(prs)
    build_shared_neuron_slide(prs)
    build_open_question_part1_slide(prs)

    new_part_divider(prs, "PART TWO", "Where Could the Neuron Tool Go Next?")
    build_applications_slide(prs)
    build_demo_plan_slide(prs)

    build_closing_slide(prs)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT_PATH)
    print(f"saved {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
