"""Deck for the 2026-11-13 weekly check-in with the professor and the
capstone team: not a findings report, a plan to share with the room, plus
the speaker notes to deliver it from. Seven slides, kept deliberately plain
(short lines, one accent color, whitespace for hierarchy) per Alex's
explicit request -- unlike make_confusion_matrix_report_deck.py, slides
here carry only what the audience needs to see in the moment; the
explaining happens out loud, and that script lives in each slide's
speaker notes (python-pptx notes_slide), not as on-slide bullets.

Slide 2 and slide 4 are each a single research question with one
supporting line, no title+body split -- the question IS the slide.
Slide 3 keeps the two experiments (the untouched-model baseline, and the
neuron probe) visually separate, with an explicit caveat that the probe
only pushes already-correct images toward dent and does not yet show it
can fix a wrong one, and that neuron 7140 wasn't tested alone outside of
one case.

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

from vlm_jspace.config import load_config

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

# validation:146 is the only crack photo in SAFE_DEMO_PHOTOS
# (scratch_photo_prescreen.py), so this is effectively the same photo
# used in the 2026-10-16 live demo, not a substitute.
DEMO_PHOTO_RELATIVE_PATH = "CarDD_COCO/val2017/000146.jpg"


def resolve_demo_photo_path() -> Path:
    config = load_config(Path(__file__).parent.parent / "experiments" / "dev-alex.toml")
    if config.paths.cardd_root is None:
        raise SystemExit("set CARDD_ROOT before running this script -- slide 1 needs the real photo")
    return Path(config.paths.cardd_root) / DEMO_PHOTO_RELATIVE_PATH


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


def add_lines(slide, left, top, width, height, lines, *, size, color, space_after=Pt(10), bullet=False) -> None:
    """Stacked lines for short facts. bullet=True prefixes each with a
    bullet glyph, for an actual list of items rather than a single fact."""
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = space_after
        run = p.add_run()
        run.text = f"•  {line}" if bullet else line
        run.font.size = size
        run.font.color.rgb = color
        run.font.name = FONT


def add_footer(slide, prs, text: str) -> None:
    add_textbox(
        slide, MARGIN, prs.slide_height - Inches(0.55), prs.slide_width - 2 * MARGIN, Inches(0.35),
        text, size=Pt(10), color=MUTED,
    )


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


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


def new_question_slide(prs: Presentation, eyebrow: str, question: str, support: str):
    """A single research question, centered, no title/body split -- the
    question is the whole slide."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, BG)
    add_textbox(
        slide, MARGIN, Inches(2.6), prs.slide_width - 2 * MARGIN, Inches(0.4),
        eyebrow, size=Pt(14), color=ORANGE, bold=True, align=PP_ALIGN.CENTER,
    )
    add_textbox(
        slide, MARGIN, Inches(3.1), prs.slide_width - 2 * MARGIN, Inches(1.3),
        question, size=Pt(34), color=NAVY, bold=True, align=PP_ALIGN.CENTER,
    )
    add_textbox(
        slide, MARGIN, Inches(4.5), prs.slide_width - 2 * MARGIN, Inches(0.6),
        support, size=Pt(16), color=MUTED, align=PP_ALIGN.CENTER,
    )
    add_footer(slide, prs, FOOTER)
    return slide


def build_demo_origin_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "WHERE THIS STARTED", "Closing Specific Neurons Changes the Answer, and the Reasoning")

    photo_left = MARGIN
    photo_top = Inches(2.25)
    photo_width = Inches(5.7)
    photo_height = Inches(3.18)  # matches the photo's real 1000x558 aspect ratio
    slide.shapes.add_picture(str(resolve_demo_photo_path()), photo_left, photo_top, width=photo_width, height=photo_height)
    add_textbox(
        slide, photo_left, photo_top + photo_height + Inches(0.1), photo_width, Inches(0.35),
        "validation:146  ·  labeled crack", size=Pt(12), color=MUTED,
    )

    col_left = photo_left + photo_width + Inches(0.5)
    col_width = prs.slide_width - MARGIN - col_left
    add_textbox(slide, col_left, Inches(2.3), col_width, Inches(0.3), "BEFORE", size=Pt(13), color=ORANGE, bold=True)
    add_textbox(slide, col_left, Inches(2.65), col_width, Inches(0.75), "crack", size=Pt(40), color=NAVY, bold=True)
    add_textbox(slide, col_left, Inches(3.9), col_width, Inches(0.65), "AFTER CLOSING NEURONS 7140, 6366", size=Pt(13), color=ORANGE, bold=True)
    add_textbox(slide, col_left, Inches(4.5), col_width, Inches(0.75), "dent", size=Pt(40), color=ORANGE, bold=True)

    add_textbox(
        slide, MARGIN, Inches(5.85), prs.slide_width - 2 * MARGIN, Inches(0.35),
        "Two things changed together: the classification, and the model's own stated reasoning.",
        size=Pt(14), color=TEXT,
    )
    add_textbox(
        slide, MARGIN, Inches(6.25), prs.slide_width - 2 * MARGIN, Inches(0.7),
        "This is the thread I want to go deeper on for the final presentation: find the neurons, "
        "close them, and track both the answer and the reasoning.",
        size=Pt(16), color=NAVY, bold=True,
    )
    set_notes(
        slide,
        "This is one of our crack photos, validation:146. It's actually the same photo I used "
        "back on October 16th, since it's the only crack image we'd cleared for live demos. "
        "The model's original answer was crack, which is correct. I found a small group of "
        "neurons tied to that answer and turned two of them off, to see whether the prediction "
        "would change, and it did: the top answer flipped to dent. What I also noticed at the "
        "time was that the model's own explanation changed along with the answer. It stopped "
        "describing a crack and started describing something that sounded like a dent. So two "
        "things moved together here, not just one: what the model answered, and what it said "
        "its reasoning was. That's the achievement I want to build on. For the final "
        "presentation, I want to go deeper on exactly this: finding the neurons behind a "
        "decision, closing them, and tracking both the output and the stated reasoning, not "
        "just the output alone.",
    )


def build_idea_one_slide(prs: Presentation) -> None:
    slide = new_question_slide(
        prs, "RESEARCH QUESTION",
        "Can we reduce crack-to-dent errors?",
        "Without hurting accuracy on the other five classes.",
    )
    set_notes(
        slide,
        "So the core question I wanted to check this week is simple: can we reduce how often "
        "crack gets mistaken for dent? And just as important, can we do that without hurting "
        "accuracy on the other five classes. That second part matters, because it would be "
        "easy to fix this one confusion by breaking something else.",
    )


def build_baseline_results_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "EXPERIMENT 1 RESULTS", "The Model Often Labels Cracks as Dents")
    add_textbox(
        slide, MARGIN, Inches(2.2), prs.slide_width - 2 * MARGIN, Inches(0.4),
        "UNTOUCHED MODEL, NO NEURONS TOUCHED -- 390 IMAGES, 65 PER CLASS", size=Pt(13), color=ORANGE, bold=True,
    )
    add_lines(
        slide, MARGIN, Inches(2.7), prs.slide_width - 2 * MARGIN, Inches(1.7),
        [
            "crack labeled dent 35.4% of the time, the sharpest one-directional confusion",
            "lamp broken labeled glass shatter 44.6% of the time, an even bigger gap",
            "68.5% accuracy overall, across all six classes",
        ],
        size=Pt(18), color=TEXT, space_after=Pt(10), bullet=True,
    )
    add_textbox(
        slide, MARGIN, Inches(4.65), prs.slide_width - 2 * MARGIN, Inches(0.4),
        "lamp broken / glass shatter is the bigger effect, but crack / dent is the pair I'm chasing this week.",
        size=Pt(13), color=MUTED,
    )
    add_textbox(
        slide, MARGIN, Inches(5.4), prs.slide_width - 2 * MARGIN, Inches(1.3),
        "I also checked this against the model's real generated text, not just its "
        "probabilities: 97.7% of outputs matched. Both methods read the same final output "
        "layer, after the full forward pass; generating just samples from it one token at a "
        "time, instead of reading the number off directly.",
        size=Pt(14), color=NAVY, bold=True,
    )
    set_notes(
        slide,
        "So here's what the 390-image run actually showed. I ran the untouched model, no "
        "neurons touched at all, across all six classes, 65 images each. Two things stood out. "
        "crack gets labeled dent 35.4% of the time, the sharpest one-directional confusion of "
        "the six classes. lamp broken gets labeled glass shatter even more often, 44.6% of the "
        "time, which is actually the bigger effect, though it's not the pair I'm chasing this "
        "week. Overall accuracy across all six classes was 68.5%.\n\n"
        "One more thing I checked, and I want to flag this because I had to think it through "
        "myself: almost all of the model's real generated answers matched what this "
        "probability method predicted, 97.7% agreement. That's not two independent checks "
        "happening to agree. Both methods read off the same place, the model's final output "
        "layer, the very end of the network after all 36 layers, not the internal layer 34 we "
        "ablate neurons in for the other experiment. Generating text just samples from that "
        "same final distribution one token at a time; the probability method reads the number "
        "directly instead of sampling. So it makes sense that they agree almost every time, "
        "they're two readouts of the same underlying signal.",
    )


def build_evidence_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "EXPERIMENT 2 RESULTS", "Closing Specific Neurons Causes the Same Flip")
    add_textbox(
        slide, MARGIN, Inches(2.2), prs.slide_width - 2 * MARGIN, Inches(0.35),
        "NEURON PROBE -- 35 CRACK IMAGES, 13 ALREADY CORRECT", size=Pt(13), color=ORANGE, bold=True,
    )
    add_lines(
        slide, MARGIN, Inches(2.65), prs.slide_width - 2 * MARGIN, Inches(1.3),
        [
            "6 / 13 flipped to dent after closing selected neurons",
            "0 / 30 random-neuron attempts flipped (5 draws × 6 images)",
        ],
        size=Pt(22), color=TEXT, space_after=Pt(8), bullet=True,
    )
    add_textbox(
        slide, MARGIN, Inches(4.35), prs.slide_width - 2 * MARGIN, Inches(1.1),
        "Neuron 7140 was in the closed group for all 6 flips, alone enough in only one. "
        "This pushes already-correct images toward dent -- it doesn't yet show the swap "
        "can fix a wrong answer.",
        size=Pt(13), color=MUTED,
    )
    set_notes(
        slide,
        "Now, the baseline tells us the confusion is real, but not why. So I tested whether "
        "specific neurons are driving it. I picked 35 crack images. Of "
        "those, only 13 were images the model already got right as crack to begin with, the "
        "other 22 were already wrong before I touched anything, so there was nothing to test "
        "on them. For each of those 13, I ranked the neurons most tied to crack and turned off "
        "the ones helping crack the most, one at a time, until dent's score passed crack's. "
        "That happened on 6 of the 13 images. As a comparison, I also tried turning off the "
        "same number of randomly picked neurons instead, 30 attempts total across those 6 "
        "images, and none of them caused the same flip, zero out of 30.\n\n"
        "One more thing I noticed: one particular neuron, 7140, was part of the group I turned "
        "off in every single one of those 6 flips. In one case it was enough by itself. In the "
        "other five, I also had to close other neurons alongside it, so I can't say yet that "
        "7140 alone is doing this in general.\n\n"
        "I want to be careful about what this does and doesn't show. All 13 of these images "
        "were already correct. So what I've shown is that closing these neurons can push a "
        "correct crack answer toward dent. I haven't shown that this can fix a wrong answer, "
        "and that's a different question I still need to test. One small aside: in one of the "
        "6 flips the model actually landed on scratch rather than dent once I checked all six "
        "classes, so I'm counting that one carefully too.",
    )


def build_idea_two_slide(prs: Presentation) -> None:
    slide = new_question_slide(
        prs, "RESEARCH QUESTION, STILL OPEN",
        "Does glare affect how the model classifies damage?",
        "Not tested yet.",
    )
    set_notes(
        slide,
        "The second idea I want to raise is more speculative. I've noticed, just from looking "
        "at images by eye, that some of them have a lot of glare, or a cluttered background, "
        "and I wonder if that's throwing the model off in ways that have nothing to do with the "
        "actual damage. I haven't tested this yet, so I want to be upfront that this is a "
        "question, not a finding.",
    )


def build_approach_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "HOW I MIGHT APPROACH IT", "What I'd Try, and What It Would Show")
    rows = [
        ("Add a synthetic glare or noise patch to the background", "See which neurons react to it"),
        ("Group images by how much glare or clutter they have", "Compare accuracy and neuron activity between groups"),
        ("Same damage under different lighting or angles (need to confirm CarDD has this)", "See if the same neurons stay active"),
        ("Read the vision encoder's attention weights (not built yet)", "See where the model is actually looking, more directly"),
    ]
    col_left = MARGIN
    col_right = MARGIN + Inches(6.1)
    top = Inches(2.3)
    add_textbox(slide, col_left, top, Inches(5.8), Inches(0.3), "WHAT I'D TRY", size=Pt(12), color=ORANGE, bold=True)
    add_textbox(slide, col_right, top, Inches(5.8), Inches(0.3), "WHAT IT WOULD SHOW", size=Pt(12), color=ORANGE, bold=True)
    row_top = top + Inches(0.5)
    row_height = Inches(1.1)
    for left_text, right_text in rows:
        add_textbox(slide, col_left, row_top, Inches(5.8), row_height, left_text, size=Pt(14), color=TEXT)
        add_textbox(slide, col_right, row_top, Inches(5.8), row_height, right_text, size=Pt(14), color=TEXT)
        row_top += row_height
    set_notes(
        slide,
        "Here are a few ways I could approach that. I could add a synthetic glare or noise "
        "patch myself, at a known spot and strength, and see which neurons react. I could group "
        "images by how much glare or clutter they already have, and compare accuracy and "
        "neuron behavior between those groups. If CarDD has the same damage shot under "
        "different lighting or angles, I could compare those directly, though I still need to "
        "confirm that data exists. And eventually, reading the vision encoder's attention "
        "weights would show where the model is actually looking, more directly than any of "
        "this, but nothing in our toolkit extracts that yet, so that one is new infrastructure, "
        "not a quick addition.\n\n"
        "One thing I want to flag: it's tempting to just mask out the damaged region and call "
        "whatever's left over background noise, and see which neurons respond to it. But "
        "that's not a safe assumption. Whatever is outside the damage box could be the rest of "
        "the car body, the sky, the road, almost anything, not necessarily noise or glare "
        "specifically. That's why I'd rather start with methods where I know what I'm testing, "
        "like adding a synthetic patch myself, instead of guessing what an untagged region "
        "represents.",
    )


def build_open_directions_slide(prs: Presentation) -> None:
    slide = new_slide(prs, "OTHER DIRECTIONS", "Open for Discussion")
    add_lines(
        slide, MARGIN, Inches(2.4), prs.slide_width - 2 * MARGIN, Inches(2.6),
        [
            "Continuous suppression dial  ·  concept only",
            "Self-explanation audit  ·  early demo already exists",
            "Mislabeled-data detection  ·  not tested",
            "Model compression / version comparison  ·  not tested",
        ],
        size=Pt(18), color=TEXT, space_after=Pt(14), bullet=True,
    )
    add_textbox(
        slide, MARGIN, Inches(5.5), prs.slide_width - 2 * MARGIN, Inches(1.0),
        "Which of these would be most useful to test next?",
        size=Pt(24), color=NAVY, bold=True,
    )
    set_notes(
        slide,
        "Beyond these two, there are a few other directions I want to put on the table, just "
        "for discussion, not commitments. A continuous suppression dial is still just a "
        "concept, we only have an on/off switch right now. The self-explanation audit actually "
        "has an early demo already built, comparing what the model says caused its answer "
        "against what we measure. Mislabeled-data detection and the model-compression and "
        "version-comparison ideas haven't been tested at all yet. So my real question for the "
        "group is: which of these would be most useful to test next?",
    )


def main() -> int:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    build_demo_origin_slide(prs)
    build_idea_one_slide(prs)
    build_baseline_results_slide(prs)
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
