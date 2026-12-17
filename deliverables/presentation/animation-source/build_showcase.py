"""Build the CCC revision and deterministic motion/static reviews from the same editable scene definitions.
Run from the repository root with the Hermes documents Python. Requires FFmpeg.
"""

from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from math import sin
from pathlib import Path
from subprocess import PIPE, Popen, run
from zipfile import ZipFile

from lxml import etree
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE
from pptx.opc.package import Part
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches as I
from pptx.util import Pt

D = Path("Presentation")
S = D / "animation-source"
O = D / "output"
BASE = O / "J-Space-Research-Showcase - Slide 2 Title Fix.pptx"
TEMPLATE = D / "CCC-jspace-capstone-final.pptx"
FINAL = O / "J-Space-Research-Showcase-Polished.pptx"
N = "0F2A55"
B = "0097D6"
U = "F26722"
G = "697C86"
W = "FFFFFF"
P = "F1F4F6"
ICE = "9CE7FF"
INK = "20394F"
SOFT = "D6E4EC"
NIGHT = "081B38"
DARK = {1, 2, 3, 4, 10, 11, 13, 16, 20, 26}
HI = [ICE, "F5A66D", "B7A9FF", "7DE0B7"]
prs = Presentation(BASE)
tpl = Presentation(TEMPLATE)
assert len(prs.slides) == 26 and round(prs.slide_width / 914400, 3) == 10
source_hash = sha256(BASE.read_bytes()).hexdigest()
with ZipFile(TEMPLATE) as z:
    A = {
        k: z.read("ppt/media/" + v)
        for k, v in dict(network="image3.png", white="image18.png", dark="image2.png").items()
    }
    theme = etree.fromstring(z.read("ppt/theme/theme1.xml"))
    assert theme.find(".//" + qn("a:dk2"))[0].get("val") == N
vehicle = Path(
    "results/h100-2026-10-02/safe-authored-assets/project-authored-vehicle.png"
).read_bytes()
A["vehicle"] = vehicle
original = Presentation(D / "J-Space-Research-Showcase.pptx")
# Reuse the authored 3D brain from the embedded opening animation. Matte the source
# silhouette at native resolution; do not enlarge and claim additional detail.
movie = original.slides[2].part.rels["rId6"].target_part.blob
raw = run(
    [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        "0.30",
        "-i",
        "pipe:0",
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "pipe:1",
    ],
    input=movie,
    capture_output=True,
)
if raw.returncode or not raw.stdout:
    raw = run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            "pipe:0",
            "-ss",
            "0.30",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "pipe:1",
        ],
        input=movie,
        capture_output=True,
        check=True,
    )
im = Image.open(BytesIO(raw.stdout)).convert("RGBA")
mask = Image.new("L", im.size)
md = ImageDraw.Draw(mask)
outline = [
    (81, 231),
    (91, 180),
    (124, 137),
    (142, 108),
    (183, 76),
    (226, 52),
    (271, 33),
    (317, 16),
    (374, 5),
    (415, 9),
    (457, 32),
    (490, 58),
    (510, 97),
    (522, 142),
    (541, 175),
    (549, 225),
    (546, 265),
    (524, 293),
    (506, 328),
    (474, 351),
    (440, 366),
    (390, 370),
    (382, 397),
    (364, 400),
    (338, 371),
    (322, 337),
    (282, 329),
    (246, 316),
    (197, 306),
    (158, 294),
    (115, 280),
    (91, 257),
]
md.polygon(outline, fill=255)
im.putalpha(mask)
im = im.crop(mask.getbbox())
buff = BytesIO()
im.save(buff, format="PNG")
A["brain"] = buff.getvalue()
# Preserve source cover artwork unchanged.
cover_shapes = list(prs.slides[0].shapes)[:4]
for j, x in enumerate(cover_shapes):
    A[f"cover{j}"] = x.image.blob
legacy = [s.notes_slide.notes_text_frame.text for s in prs.slides]

# Import the template theme and embedded font parts without modifying either input.
for master in prs.slide_masters:
    rels = [r for r in master.part.rels.values() if r.reltype.endswith("/theme")]
    for r in rels:
        r.target_part._blob = etree.tostring(
            theme, xml_declaration=True, encoding="UTF-8", standalone=True
        )
font_list = tpl.part._element.find(qn("p:embeddedFontLst"))
if font_list is not None:
    copied = deepcopy(font_list)
    for j, e in enumerate(copied.iter()):
        rid = e.get(qn("r:id"))
        if rid:
            old = tpl.part.rels[rid]
            name = prs.part.package.next_partname("/ppt/fonts/cccFont%d.fntdata")
            part = Part(name, old.target_part.content_type, prs.part.package, old.target_part.blob)
            e.set(qn("r:id"), prs.part.relate_to(part, old.reltype))
    cur = prs.part._element.find(qn("p:embeddedFontLst"))
    if cur is not None:
        prs.part._element.replace(cur, copied)
    else:
        prs.part._element.insert_element_before(
            copied,
            "p:custShowLst",
            "p:photoAlbum",
            "p:custDataLst",
            "p:defaultTextStyle",
            "p:extLst",
        )
    prs.part._element.set("embedTrueTypeFonts", "1")

SC = []


class Slide:
    def __init__(self, n, chapter, title="", sub=""):
        self.n = n
        self.s = prs.slides[n - 1]
        self.ob = []
        self.beats = []
        self.dark = n in DARK
        self.fg = W if self.dark else N
        self.muted = SOFT if self.dark else INK
        self.bg = "F1F4F6" if n in {7, 14, 18, 21, 23, 25} else W
        for x in list(self.s.shapes):
            x._element.getparent().remove(x._element)
        for tag in ("p:timing", "p:transition"):
            v = self.s._element.find(qn(tag))
            if v is not None:
                self.s._element.remove(v)
        self.s._element.set("showMasterSp", "0")
        self.s.background.fill.solid()
        self.s.background.fill.fore_color.rgb = RGBColor.from_string(
            NIGHT if self.dark else self.bg
        )
        if n in (1, 2):
            for j in range(3):
                self.pic(f"cover{j}", 0, 0, 10, 5.625)
        elif self.dark:
            self.pic("network", 0, 0, 10, 5.625)
        self.pic("white" if self.dark else "dark", 0.54, 0.38, 1.04, 0.27, fit=True)
        self.text(
            chapter,
            0.54 if n in (1, 2) else 1.78,
            0.39,
            7.62,
            0.25,
            11,
            ICE if self.dark else INK,
            True,
        )
        if n in (1, 2):
            self.ob[-1]["x"] = 1.79
            self.ob[-1]["shape"].left = I(1.79)
        if n >= 3:
            self.rect(9.12, 0.44, 0.34, 0.027, U)
            self.text(title, 0.54, 0.83, 8.96, 0.58, 32, self.fg, True)
            if sub:
                self.text(sub, 0.56, 1.48, 8.88, 0.36, 17, self.muted)
            self.text(f"{n:02d}", 9.06, 5.25, 0.39, 0.19, 10, self.muted, align="right")
        self.title = title or chapter
        self.entry = ""
        SC.append(self)

    def record(self, typ, shape, x, y, w, h, **opts):
        self.ob.append(dict(typ=typ, shape=shape, x=x, y=y, w=w, h=h, **opts))
        return self.ob[-1]

    def text(self, t, x, y, w, h, sz=19, c=None, bold=False, align="left", segments=None):
        from pptx.enum.text import PP_ALIGN

        c = c or self.fg
        sh = self.s.shapes.add_textbox(*map(I, (x, y, w, h)))
        f = sh.text_frame
        f.word_wrap = False
        f.auto_size = MSO_AUTO_SIZE.NONE
        f.vertical_anchor = MSO_ANCHOR.MIDDLE
        f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = Pt(0)
        p = f.paragraphs[0]
        p.space_before = p.space_after = Pt(0)
        p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[
            align
        ]
        runs = segments or [(t, c, bold)]
        for words, ink, weight in runs:
            r = p.add_run()
            r.text = words
            r.font.name = "Barlow"
            r.font.size = Pt(sz)
            r.font.bold = weight
            r.font.color.rgb = RGBColor.from_string(ink)
        return self.record("text", sh, x, y, w, h, runs=runs, sz=sz, align=align)

    def rect(self, x, y, w, h, c, oval=False):
        sh = self.s.shapes.add_shape(
            MSO_SHAPE.OVAL if oval else MSO_SHAPE.RECTANGLE, *map(I, (x, y, w, h))
        )
        sh.fill.solid()
        sh.fill.fore_color.rgb = RGBColor.from_string(c)
        sh.line.fill.background()
        return self.record("oval" if oval else "rect", sh, x, y, w, h, c=c)

    def pic(self, key, x, y, w, h, fit=False):
        if fit:
            iw, ih = picture(key).size
            k = min(w / iw, h / ih)
            x += (w - k * iw) / 2
            y += (h - k * ih) / 2
            w = iw * k
            h = ih * k
        sh = self.s.shapes.add_picture(BytesIO(A[key]), *map(I, (x, y, w, h)))
        return self.record("pic", sh, x, y, w, h, key=key)

    def line(self, pts, c=B, th: float = 2):
        b = self.s.shapes.build_freeform(round(I(pts[0][0])), round(I(pts[0][1])))
        b.add_line_segments([(round(I(x)), round(I(y))) for x, y in pts[1:]], close=False)
        sh = b.convert_to_shape()
        sh.fill.background()
        sh.line.color.rgb = RGBColor.from_string(c)
        sh.line.width = Pt(th)
        return self.record("line", sh, 0, 0, 0, 0, pts=pts, c=c, th=th)

    def arrow(self, x, y, x2, c=B):
        return self.line(
            [(x, y), (x2, y), (x2 - 0.11, y - 0.075), (x2, y), (x2 - 0.11, y + 0.075)], c, 1.8
        )

    def label(self, t, x, y, w: float = 3, c=None):
        return self.text(t, x, y, w, 0.24, 12, c or (ICE if self.dark else "126886"), True)

    def foot(self, t):
        return self.text(t, 0.56, 4.88, 8.85, 0.36, 17, self.muted, True)

    def beat(self, label, *items):
        self.beats.append(
            (label, [(a, 0, 0.47, "in", None) if isinstance(a, dict) else a for a in items])
        )

    def note(self, entry, method="", refs=""):
        self.entry = entry
        self.method = method
        self.refs = refs
        old = (
            legacy[self.n - 1].split("\n\nAnimation begins", 1)[0]
            if self.n >= 12 or self.n in {7, 8, 9, 10}
            else ""
        )
        self.s.notes_slide.notes_text_frame.text = (
            "ENTRY: "
            + entry
            + "\n"
            + "\n".join(f"CLICK {i}: {v[0]}" for i, v in enumerate(self.beats, 1))
            + "\n\n"
            + method
            + ("\nSource: " + refs if refs else "")
            + ("\n\nPrior technical/source notes:\n" + old if old else "")
        )


def wait(o, t, ms=0.47):
    return o, t, ms, "in", None


def fly(o, t, ms, path):
    # Sample a Catmull–Rom curve once; both PowerPoint and the preview use it.
    pts = [path[0], *path, path[-1]]
    sampled = [path[0]]
    for j in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[j - 1 : j + 3]
        for m in range(1, 9):
            u = m / 8
            sampled.append(
                tuple(
                    0.5
                    * (
                        2 * b
                        + (-a + c) * u
                        + (2 * a - 5 * b + 4 * c - d) * u * u
                        + (-a + 3 * b - 3 * c + d) * u * u * u
                    )
                    for a, b, c, d in zip(p0, p1, p2, p3)
                )
            )
    return o, t, ms, "pulse", sampled


def drop(o, t):
    return o, t, 0.60, "out", [(0, 0), (0, 1.1)]


@lru_cache
def picture(key):
    return Image.open(BytesIO(A[key])).convert("RGBA")


def start(n, chapter, title="", sub=""):
    return Slide(n, chapter, title, sub)


def cover_title(s):
    lines = [
        s.text(t, 0.58, 1.55 + j * 0.35, 4.65, 0.33, 20, "E2EDF5")
        for j, t in enumerate(
            [
                "Discovering and Manipulating",
                "Reasoning Workspaces in",
                "Vision-Language Models Using",
            ]
        )
    ]
    s.rect(0.59, 2.73, 0.68, 0.028, U)
    s.text("J-Space", 0.54, 2.85, 4.28, 1.05, 72, W, True)
    return lines


s = start(1, "UIUC CHICAGO CAPSTONE  /  FALL 2026")
lines = cover_title(s)
s.beat(
    "After the audience reads the full title, advance once. The three supporting lines fall away in order; J-Space and the vehicle hold.",
    *[drop(x, i * 0.11) for i, x in enumerate(lines)],
)
s.note("Complete project title and illustrated vehicle; pause before advancing.")
s = start(2, "RESEARCH INSPIRATION")
cover = cover_title(s)
for v in cover:
    s.ob.remove(v)
    node = v["shape"]._element
    node.getparent().remove(node)
s.rect(0.54, 4.53, 8.92, 0.70, N)
s.rect(0.54, 4.53, 0.033, 0.70, B)
s.label("SOURCE  /  ANTHROPIC", 0.70, 4.57, 3)
s.text(
    "Verbalizable Representations Form a Global Workspace in Language Models",
    0.70,
    4.80,
    8.54,
    0.23,
    16,
    W,
    True,
)
s.text("Gurnee et al.", 0.70, 5.04, 3, 0.15, 11, SOFT)
s.note("The same static J-Space title, with the research attribution below. No build.")

s = start(3, "THE RIDDLE", "What animal barks?", "Think of the answer. Don’t say it yet.")
brain = s.pic("brain", 4.79, 1.43, 4.02, 3.38, True)
paths = [
    [(5.7, 3.33), (6.12, 3.04), (6.59, 2.86), (7.06, 2.58), (7.51, 2.46)],
    [(5.7, 3.33), (6.11, 3.54), (6.63, 3.58), (7.32, 3.35), (7.9, 3.49)],
]
pulses = [
    s.rect(x - 0.042, y - 0.042, 0.084, 0.084, c, True)
    for (x, y), c in zip([p[0] for p in paths], [ICE, "A5B6FF"])
]
caption = s.foot("Before an answer is reported, internal activity is already changing.")
s.beat(
    "Reveal the brain and let the currents travel. Pause on the brain before advancing.",
    wait(brain, 0, 0.64),
    *[
        fly(o, 0.58 + j * 0.13, 1.02, [(x - p[0][0], y - p[0][1]) for x, y in p])
        for j, (o, p) in enumerate(zip(pulses, paths))
    ],
    wait(caption, 1.35, 0.50),
)
s.note(
    "Question only. Let the audience answer silently.",
    "The brain and travelling currents are teaching artwork, not a biological recording or measured model activity.",
)

s = start(
    4,
    "FROM ACTIVITY TO AN ANSWER",
    "Several candidates. One reported answer.",
    "One way to picture competing signals before an answer.",
)
s.pic("brain", 4.79, 1.43, 4.02, 3.38, True)
for i, (word, c) in enumerate(zip(["dog", "cat", "wolf", "animal"], HI)):
    yy = 2.03 + i * 0.57
    label = s.text(word, 0.80, yy, 1.42, 0.40, 25, c, True)
    signal = s.line(
        [
            (2.09, yy + 0.21),
            (2.78, yy + 0.21),
            (3.04, yy + 0.10),
            (3.31, yy + 0.31),
            (3.61, yy + 0.21),
            (5.33, yy + 0.21),
        ],
        c,
        1.45,
    )
    s.beat(f"Reveal {word} with its color-matched signal.", label, wait(signal, 0.12))
dom = s.line(
    [(2.09, 2.24), (2.78, 2.24), (3.04, 2.13), (3.31, 2.34), (3.61, 2.24), (5.33, 2.24)], ICE, 4
)
ans = s.text("Answer: DOG", 0.77, 4.51, 4, 0.33, 22, W, True)
bridge = s.foot("How would we recognize that pattern as “dog”?")
s.beat(
    "Emphasize the dog signal, then report the answer and ask how we could recognize it.",
    dom,
    wait(ans, 0.28),
    wait(bridge, 0.52),
)
s.note(
    "The same brain from the riddle; no candidate labels yet.",
    "This is a teaching analogy, not a measured account of human or model activity. A J-Space coefficient is not an output probability.",
)

s = start(
    5,
    "BUILD A REFERENCE",
    "How can we link a word to internal activity?",
    "Keep the word fixed. Change the sentence.",
)
s.pic("brain", 3.47, 1.96, 2.95, 2.58, True)
s.label("KNOWN CONTEXTS", 0.56, 1.99)
s.label("ACTIVITY PATTERNS", 6.76, 1.99, 2.65)
for i, (pre, post) in enumerate(
    [("The ", " barked."), ("A guide ", " helped."), ("The ", " chased a ball.")]
):
    y = 2.55 + i * 0.60
    word = s.text(
        "",
        0.58,
        y - 0.14,
        2.73,
        0.29,
        18,
        segments=[(pre, INK, False), ("dog", "007BAA", True), (post, INK, False)],
    )
    path = [
        (2.85, y),
        (3.46, y),
        (3.94, 3.34),
        (4.43, 3.17),
        (4.90, 3.46),
        (5.46, 3.12),
        (6.13, y),
        (6.72, y),
    ]
    guide = s.line(path, "CBDCE6", 1.0)
    pulse = s.rect(path[0][0] - 0.045, path[0][1] - 0.045, 0.09, 0.09, B, True)
    coords = [
        (
            6.66 + j * 0.086,
            y
            + (0.042 + i * 0.016)
            * (sin(j * (0.55 + i * 0.31)) + sin(j * (1.58 - i * 0.19)) * 0.55),
        )
        for j in range(30)
    ]
    trace = s.line(coords, "0879A5" if i == 2 else ["47738B", "346B86"][i], 2.45)
    trace["draw"] = i + 1
    s.beat(
        f"Reveal “{pre}dog{post}”; follow the pulse through the brain and leave the distinct trace on screen.",
        word,
        wait(guide, 0.12, 0.15),
        fly(pulse, 0.32, 1.03, [(x - path[0][0], yy - path[0][1]) for x, yy in path]),
        (trace, 1.24, 0.51, "draw", None),
    )
question = s.foot("What small change inside the model would increase the score for “dog”?")
s.beat("Pause over the three traces, then reveal the sensitivity question.", question)
s.note(
    "Labels and brain are on screen; no sentences or traces.",
    "Say: Same word, different sentences, different patterns. None of these traces is a universal dog signal. The traces and motions are explanatory artwork, not data and not averaged to make the dictionary. The next slide asks about the effect of a small change, not what a raw trace looks like.",
    "docs/methods/jlens-contract.md",
)

s = start(
    6,
    "MEASURE INFLUENCE",
    "A small change here affects activity there",
    "Follow one earlier coordinate to one later response.",
)
s.label("EARLIER ACTIVITY", 0.72, 2.05)
s.label("LATER ACTIVITY", 6.88, 2.05, 2.35)
for j in range(4):
    s.rect(1.0, 2.58 + j * 0.43, 1.52 if j == 1 else 1.0 + j * 0.16, 0.13, SOFT)
    s.rect(7.12, 2.58 + j * 0.43, 1.30 if j == 2 else 0.80 + j * 0.12, 0.13, SOFT)
x = s.rect(2.53, 3.01, 0.34, 0.13, B)
a = s.text("Small nudge", 0.78, 4.22, 2.70, 0.32, 19, N, True)
y = s.rect(8.44, 3.44, 0.54, 0.13, U)
arr = s.arrow(3.03, 3.16, 6.76)
b = s.text("Later response", 6.87, 4.22, 2.58, 0.32, 19, N, True)
s.beat("Nudge one earlier coordinate; highlight it without changing the others.", x, a)
s.beat("Follow the change to one later coordinate.", arr, wait(y, 0.34), wait(b, 0.34))
s.beat(
    "Name the relationship: one entry of a Jacobian.",
    s.foot("A Jacobian records how small changes here affect activity there."),
)
s.note(
    "Earlier and later states with their coordinates.",
    "The nudge explains local sensitivity. The implementation computes derivatives with autograd and frozen weights; it does not estimate a Jacobian by editing a visible bar.",
    "docs/methods/jlens-contract.md",
)


def values(seed):
    return [(i * i + 2 * j + seed * (i + j + 1)) % 5 for j in range(4) for i in range(4)]


mean_map = [sum(c) / 3 for c in zip(*(values(j + 2) for j in range(3)))]


def grid(s, x, y, vals, sz=0.255):
    palette = ["E3EDF3", "BEDBE9", "75B8D6", "2B86AF", "185475"]
    return [
        s.rect(x + (k % 4) * sz, y + (k // 4) * sz, sz - 0.027, sz - 0.027, palette[round(v)])
        for k, v in enumerate(vals)
    ]


s = start(
    7,
    "THE JACOBIAN",
    "One map per context",
    "Rows: later coordinates. Columns: earlier coordinates.",
)
for j, (label, x) in enumerate(
    [("CONTEXT A", 0.68), ("CONTEXT B", 2.75), ("CONTEXT C", 4.82), ("AVERAGED MAP", 7.85)]
):
    elements = [
        s.label(label, x, 2.27, 1.67),
        *grid(s, x, 2.70, mean_map if j == 3 else values(j + 2), 0.291),
    ]
    if j == 0:
        elements.append(s.text("One cell = one sensitivity", 0.68, 4.04, 2.66, 0.28, 14, INK))
    if j == 3:
        elements.extend(
            [
                s.arrow(6.22, 3.27, 7.48),
                s.foot("Average the maps across reference contexts, not the activity traces."),
            ]
        )
    s.beat("Show " + label.lower() + ".", *elements)
s.note(
    "Only the title and axis orientation.",
    "Per prompt: sum reachable later target-position effects for each retained source position, then average over eligible source positions. Exclude specified leading and final prompt positions. Arithmetic mean over successful prompts; no global token pooling.",
    "docs/methods/jlens-contract.md",
)

s = start(
    8,
    "CONNECT TO THE VOCABULARY",
    "Bring a token direction back",
    "Use the model’s existing vocabulary and learned output weights.",
)
x = [
    s.label("LEARNED OUTPUT DIRECTION", 0.65, 2.22, 2.95),
    s.text("dog", 0.68, 2.76, 2.80, 0.55, 43, N, True),
    s.line([(1.0, 3.67), (2.20, 3.67), (2.52, 3.47)], B, 3),
]
y = [s.label("AVERAGED JACOBIAN", 3.91, 2.22, 2.62), *grid(s, 4.33, 2.77, mean_map, 0.243)]
z = [
    s.label("EARLIER-LAYER DIRECTION", 6.69, 2.22, 2.86),
    s.text("dog", 6.73, 2.76, 2.74, 0.55, 43, N, True),
    s.line([(7.08, 3.74), (8.12, 3.53), (8.78, 3.68)], U, 3),
    s.foot("The token keeps its label; its reference direction now lives earlier."),
]
s.beat("Pick the model’s existing output direction for dog.", *x)
s.beat("Bring in the averaged sensitivity map.", *y)
s.beat(
    "Connect map and output direction; reveal the token-linked direction in the earlier layer.",
    s.arrow(2.80, 3.26, 3.84),
    s.arrow(5.53, 3.26, 6.48),
    *[wait(v, 0.24) for v in z],
)
s.note(
    "Title and setup only.",
    "If J is [later, earlier], the early column direction is Jᵀ times the adjusted output column (equivalently adjusted output row × J). Apply learned final RMS gain to the unembedding row, then normalize the pulled-back direction. Distinguish this from applying the final norm once in forward readout. The vocabulary is not relearned.",
    "docs/methods/jlens-contract.md",
)

s = start(
    9,
    "BUILD THE DICTIONARY",
    "Repeat for the vocabulary",
    "Each eligible tokenizer entry gets a labeled reference direction.",
)
for j, (label, pts) in enumerate(
    [
        ("dog", [(2.40, 2.50), (3.25, 2.34), (4.05, 2.63)]),
        ("scratch", [(2.40, 3.13), (3.30, 3.27), (4.05, 2.96)]),
        ("lamp", [(2.40, 3.72), (3.30, 3.86), (4.05, 3.70)]),
    ]
):
    s.beat(
        "Add the direction labeled " + label + ".",
        s.text(label, 0.78, 2.33 + j * 0.61, 1.60, 0.34, 25, N, True),
        s.line(pts, B, 3),
    )
s.beat(
    "Expand from examples to the verified dictionary size.",
    s.text("151,651", 5.24, 2.43, 4.17, 0.89, 61, N, True),
    s.text("eligible token directions", 5.30, 3.37, 4.05, 0.41, 23, N, True),
    s.foot("An overcomplete dictionary, not 151,651 independent dimensions."),
)
s.note(
    "The dictionary idea; entries and scale are held back.",
    "The full-width dictionary contains 151,651 eligible tokenizer entries in a 3,584-dimensional activation space. Familiar labels are shorthand for token pieces.",
    "web_application/experiment_results/experiment-a6-jspace-v1-h100/README.md",
)

s = start(10, "RETURN TO THE RIDDLE", "Now describe part of the activity", "What animal barks?")
s.label("CAPTURED ACTIVITY", 0.67, 2.16)
s.line(
    [
        (x := 0.70 + j * 0.089, 3.10 + 0.17 * sin(j * 0.59) + 0.09 * sin(j * 1.21))
        for j in range(40)
    ],
    ICE,
    2.9,
)
s.arrow(4.41, 3.10, 5.11, ICE)
items = []
for j, (word, w) in enumerate(
    [("dog", 2.56), ("bark", 1.21), ("animal", 0.80), ("remainder", 1.95)]
):
    y = 2.18 + j * 0.54
    item = (
        s.text(word, 5.21, y, 1.62, 0.32, 18, W, j == 3),
        s.rect(6.95, y + 0.08, w, 0.17, "AAC0D6" if j == 3 else B),
    )
    items.append(item)
s.beat(
    "Fit a few weighted dictionary directions to describe part of the activity.",
    *[v for a in items[:3] for v in a],
)
s.beat(
    "Reveal the remainder; leave it visible alongside the fitted directions.",
    *items[3],
    s.foot("Readable components describe part of the signal, not all of it."),
)
s.note(
    "Return to the riddle and its unknown activity.",
    "Bar sizes are schematic coefficients, not probabilities or measured dog scores. Reading a hidden state is not the same as compressing a clean-minus-masked edit, and readability does not establish causal use.",
    "docs/methods/jlens-contract.md",
)

s = start(
    11,
    "FROM ANALOGY TO EXPERIMENT",
    "Now ask it of a vision-language model",
    "Can we find evidence the model never reports?",
)
old_brain = s.pic("brain", 3.42, 1.94, 3.10, 2.74, True)
model = s.rect(3.84, 2.17, 2.36, 2.18, N)
layers = [s.rect(4.04, 2.47 + i * 0.39, 1.96, 0.095, c) for i, c in enumerate([ICE, B, ICE, U])]
label = s.text("Qwen2.5-VL-7B-Instruct", 0.85, 4.63, 8.30, 0.45, 25, W, True, "center")
s.beat(
    "Crossfade the brain into the Qwen schematic at the same location, then name the model.",
    (old_brain, 0, 0.79, "out", None),
    wait(model, 0, 0.79),
    *[wait(v, 0.23, 0.69) for v in layers],
    wait(label, 0.68, 0.50),
)
s.note(
    "The familiar brain visual, centered.",
    "The brain introduced the question. Actual experiments inspect Qwen residual states, not physical electricity.",
)

s = start(
    12, "RESEARCH SETUP", "Qwen and CarDD", "CarDD contains 4,000 annotated vehicle-damage images."
)
photo = s.pic("vehicle", 0.59, 2.04, 2.90, 1.52, True)
photo_label = s.text("Vehicle schematic", 0.62, 3.68, 2.81, 0.27, 15, INK, False, "center")
q = s.rect(4.06, 2.41, 1.65, 0.86, N)
qt = s.text("Qwen", 4.06, 2.57, 1.65, 0.46, 26, W, True, "center")
labels = [
    s.text(t, 6.48 + (i % 2) * 1.52, 2.13 + (i // 2) * 0.49, 1.50, 0.36, 17, N, True)
    for i, t in enumerate(["Dent", "Scratch", "Crack", "Glass shatter", "Tire flat", "Lamp broken"])
]
s.beat(
    "Introduce the annotated vehicle image input; the drawing is a schematic.", photo, photo_label
)
s.beat("Show the Qwen vision-language model.", s.arrow(3.39, 2.86, 3.98), q, qt)
s.beat(
    "Reveal the six CarDD categories.",
    s.arrow(5.75, 2.86, 6.36),
    *labels,
    s.foot("Dataset size is separate from the cohorts used in each study."),
)
s.note(
    "Dataset name and total image count.",
    "The vehicle is project-authored explanatory artwork, not a CarDD photograph. No cleared local CarDD photograph was available for this build.",
    "docs/cardd-integrity.md; docs/cardd-schema.md",
)

s = start(
    13,
    "FIND THE OMISSION",
    "A broken lamp can go unreported",
    "The image can contain evidence the response leaves out.",
)
s.pic("vehicle", 0.68, 2.00, 4.70, 2.22, True)
s.label("VEHICLE SCHEMATIC", 0.75, 4.40, 3.1)
a = s.text("Annotated lamp damage", 5.63, 2.42, 3.70, 0.38, 22, ICE, True)
b = s.text("No lamp mention", 5.63, 3.25, 3.70, 0.47, 28, W, True)
s.beat("Point to the evidence in the schematic.", a)
s.beat(
    "Contrast evidence with omission. No generated quotation is being shown.",
    b,
    s.foot("Was the evidence missing internally, or just missing from the report?"),
)
s.note(
    "Constructed teaching example; not a logged response.",
    "Omission of an annotated lamp does not show that internal evidence is absent.",
    "web_application/experiment_results/h100-followup-2026-10-02/README.md",
)


def chart(s, rows, unit, footer, denom, maxv: float = 1, gate=None):
    x = 3.10
    w = 5.12
    top = 2.28
    space = min(0.43, 2.20 / max(1, len(rows)))
    s.label(unit, x, 1.95, 6)
    for j, (name, v, value, c) in enumerate(rows):
        y = top + j * space
        s.rect(x, y + 0.14, w, 0.013, "D5DFE6")
        label = s.text(name, 0.60, y - 0.015, 2.42, 0.32, 17, N, True)
        val = s.text(value, 8.37, y - 0.013, 1.01, 0.31, 17, N, True, "right")
        bars = [s.rect(x, y + 0.062, w * v / maxv, 0.17, c)] if v else []
        s.beat(f"Reveal {name}: {value}.", label, *bars, val)
    if gate is not None:
        gx = x + w * gate / maxv
        line = s.line([(gx, top - 0.045), (gx, top + space * (len(rows) - 1) + 0.31)], U, 1.4)
        s.beat(
            "Reveal the 20% prespecified coverage gate.",
            line,
            s.text(
                "20% gate", gx + 0.06, top + space * (len(rows) - 1) + 0.32, 1.2, 0.23, 13, N, True
            ),
        )
    s.text(denom, 0.56, 4.49, 8.89, 0.29, 15, INK)
    s.beat("Hold the comparison and state the inference.", s.foot(footer))


s = start(
    14,
    "TEST THE VISUAL EVIDENCE",
    "Mask the damage, then mask a control",
    "Same images. Three conditions. Generated focal-label reporting.",
)
chart(
    s,
    [
        ("Intact", 0.6604, "66.04%", G),
        ("Damage masked", 0.4123, "41.23%", U),
        ("Control masked", 0.6343, "63.43%", B),
    ],
    "FOCAL LABEL REPORTED",
    "Target masking reduced reporting more than matched control masking.",
    "134 matched validation images; control masks were matched by area.",
)
for j in range(3):
    xx = 3.08 + 1.76 * j
    y = 3.76
    outline = s.line(
        [
            (xx, y + 0.27),
            (xx + 0.09, y + 0.15),
            (xx + 0.27, y + 0.14),
            (xx + 0.42, y),
            (xx + 0.79, y),
            (xx + 0.96, y + 0.14),
            (xx + 1.24, y + 0.16),
            (xx + 1.32, y + 0.27),
            (xx, y + 0.27),
        ],
        G,
        1.15,
    )
    s.beats[j][1].append(wait(outline, 0.10))
    if j:
        s.beats[j][1].append(
            wait(
                s.rect(xx + (0.09 if j == 1 else 0.58), y + 0.145, 0.18, 0.135, U if j == 1 else B),
                0.27,
            )
        )
s.text("Mask placement schematic", 3.08, 4.11, 4, 0.21, 12, INK)
s.note(
    "The cohort and metric before the three conditions.",
    "Paired target minus matched control: −22.20 percentage points. Matching and aggregation are at the original-image level. No synthetic car is shown as an actual data point.",
    "web_application/experiment_results/h100-followup-2026-10-02/README.md",
)
s = start(
    15,
    "READ THE HIDDEN STATE",
    "Omitted damage was still readable",
    "Can a readout distinguish omitted positives from annotation negatives?",
)
chart(
    s,
    [
        ("Supervised probe", 0.9688, "0.9688", B),
        ("J100 proxy", 0.6034, "0.6034", "3B7196"),
        ("Ordinary proxy", 0.4027, "0.4027", G),
    ],
    "AUROC  /  DISCRIMINATION",
    "A readable signal is not proof the model used it to answer.",
    "112 omitted lamp positives and 671 lamp annotation-negative images.",
)
s.note(
    "Explain AUROC as how well a score ranks positives above negatives.",
    "Closed prompt, layer 22/pre-generation, same subset across readouts. AUROC is discrimination, not answer accuracy or causal use.",
    "web_application/experiment_results/h100-followup-2026-10-02/README.md",
)

s = start(
    16,
    "FROM OBSERVATION TO INTERVENTION",
    "Can clean activity restore a report?",
    "Take the same photograph through two controlled runs.",
)
a = s.label("INTACT RUN", 0.72, 2.29, 3)
b = s.label("MASKED RUN", 0.72, 3.61, 3)
s.line([(2.31, 2.42), (7.82, 2.42)], "5C7795", 2)
s.line([(2.31, 3.74), (7.82, 3.74)], "5C7795", 2)
c = s.rect(4.02, 2.30, 0.65, 0.24, B)
d = s.rect(4.02, 3.62, 0.65, 0.24, U)
e = s.line([(4.35, 2.62), (4.35, 3.51), (4.24, 3.38), (4.35, 3.51), (4.46, 3.38)], ICE, 2.8)
s.beat("Identify the clean source and the masked destination.", a, b, c)
s.beat("Transfer selected clean activations into the masked run.", e, wait(d, 0.42))
s.beat(
    "Generate again from the masked input.",
    s.text("Generate again", 6.14, 3.24, 3.02, 0.41, 22, W, True),
    s.foot("This privileged clean reference is not available in ordinary inference."),
)
s.note(
    "Two aligned runs of the same input, one intact and one masked.",
    "Eligible pairs are clean-report/ masked-omission pairs. Copying with frozen weights changes activations, not the input image or model weights.",
    "web_application/experiment_results/experiment-a2-v1-a100/README.md",
)

s = start(
    17,
    "WHERE IN THE MODEL?",
    "Early edits restored reports",
    "Same full-prefix copy. Different intervention layers.",
)
chart(
    s,
    [("Early · block 0", 35 / 36, "35/36", B), ("Late · block 19", 0, "0/36", U)],
    "GENERATED LAMP REPORTS RECOVERED",
    "A late score change did not imply a restored report.",
    "36 eligible image–prompt pairs from 24 photographs.",
)
for j in range(20):
    s.rect(3.10 + j * 0.234, 3.63, 0.19, 0.22, SOFT)
for n, j, c in [(0, 0, B), (1, 19, U)]:
    s.beats[n][1].append(wait(s.rect(3.10 + j * 0.234, 3.63, 0.19, 0.22, c), 0.14))
s.label("SAME MODEL, DIFFERENT BLOCKS", 3.10, 3.94, 4.05)
s.note(
    "Same source, different destination layer.",
    "Earlier late-layer studies shifted scores and had no generated lamp recovery. The matched earlier-prefix comparison used 36 eligible pairs.",
    "results/experiment-a-v1-a100/README.md; web_application/experiment_results/experiment-a2-v1-a100/README.md",
)
s = start(
    18,
    "WHICH POSITIONS?",
    "The recovery was in image tokens",
    "At the early site, narrow the copy to different token groups.",
)
chart(
    s,
    [
        ("Full prefix", 33 / 34, "33/34", G),
        ("Image only", 32 / 34, "32/34", B),
        ("Non-image only", 0, "0/34", U),
    ],
    "GENERATED LAMP REPORTS RECOVERED",
    "The image-only intervention nearly matched the full-prefix copy.",
    "Repeat study: 34 eligible image–prompt pairs from 24 fresh training photos.",
)
for j in range(16):
    s.rect(3.10 + j * 0.25, 3.77, 0.20, 0.19, B if 3 <= j < 12 else G)
s.text("Image", 4.53, 4.06, 1.28, 0.22, 13, N, True)
s.text("Non-image", 6.17, 4.06, 1.27, 0.22, 13, N)
s.note(
    "Separate image positions from everything else.",
    "Earlier initial image-only 29/34; this slide shows the repeat study. All patched inputs remain masked.",
    "web_application/experiment_results/experiment-a4-v1-h100/README.md",
)
s = start(
    19,
    "HOW LOCAL?",
    "A lamp region was often enough",
    "Copy selected visual positions from the matched intact run.",
)
chart(
    s,
    [("Lamp region", 34 / 40, "34/40", B), ("All image positions", 38 / 40, "38/40", G)],
    "GENERATED LAMP REPORTS RECOVERED",
    "A region-localized copy retained much of the restoration effect.",
    "40 eligible image–prompt pairs from 24 fresh training photographs.",
)
for j in range(36):
    p0 = s.rect(
        3.10 + (j % 12) * 0.19,
        3.37 + (j // 12) * 0.19,
        0.16,
        0.16,
        B if j in {9, 10, 11, 21, 22, 23, 34} else SOFT,
    )
    s.beats[0][1].append(wait(p0, 0.20))
s.text("Lamp-position schematic", 5.61, 3.60, 3.56, 0.27, 15, N)
s.note(
    "Move from all image positions to a small annotated region.",
    "Full prefix: 39/40; lamp region used 20.00% of visual tokens on average over photos. Region selection uses annotation access.",
    "web_application/experiment_results/experiment-a5-v1-h100/README.md",
)

s = start(
    20,
    "FROM COPYING TO COMPACT EDITS",
    "Can a smaller edit carry the signal?",
    "Start with the clean-minus-masked activation change.",
)
full = s.text("Full change", 0.76, 2.67, 2.65, 0.53, 30, W, True)
s.line([(3.14, 2.99), (4.02, 2.99)], ICE, 2)
s.beat("Reveal the full clean-minus-masked change.", full)
for j, (name, desc, c) in enumerate(
    [
        ("SVD", "Basis fitted to training activation changes", ICE),
        ("J-Space", "Basis labeled by model vocabulary", "FFBD94"),
    ]
):
    y = 2.12 + 1.23 * j
    connector = s.line([(4.02, 2.99), (4.37, y + 0.30), (5.02, y + 0.30)], c, 2)
    s.beat(
        f"Explain {name}.",
        connector,
        s.text(name, 5.12, y, 3.8, 0.39, 27, c, True),
        s.text(desc, 5.12, y + 0.49, 4.23, 0.35, 16, SOFT),
    )
s.beat(
    "Distinguish reconstructing the change from restoring behavior.",
    s.foot("A better reconstruction need not restore the missing report."),
)
s.note(
    "Introduce the full activation change as the object to compress.",
    "SVD is a data-fitted numerical basis; the J-Space dictionary uses vocabulary-linked directions. The native copy is distinct from both.",
    "web_application/experiment_results/experiment-a6-jspace-v1-h100/README.md; web_application/experiment_results/experiment-a8-v2/README.md",
)

s = start(
    21,
    "FIXED-COHORT COMPARISON",
    "The compact J-Space edit fell short",
    "On a small reused cohort, generated lamp recovery was the endpoint.",
)
chart(
    s,
    [
        ("Native copy", 0.9, "9/10", G),
        ("SVD · K=10", 0.8, "8/10", B),
        ("J-Space", 0, "0/10", U),
        ("Ordinary / random", 0, "0/10", G),
    ],
    "GENERATED LAMP REPORTS RECOVERED",
    "The tested sparse J-Space edit did not recover a report.",
    "10 eligible image–prompt pairs from 8 reused photographs.",
)
s.note(
    "Use the same axis and denominator for all controls.",
    "J-Space K=1/5/10/25 and all tested ordinary/rank-norm-matched random families recovered 0/10 each; sham was also 0/10. Do not infer absence of all useful information.",
    "web_application/experiment_results/experiment-a6-jspace-v1-h100/README.md",
)
s = start(
    22,
    "TRY A REUSABLE EDIT",
    "A fixed edit was not selective",
    "Same training-derived SVD edit; no clean donor for an evaluation image.",
)
for j, (name, a, b, c) in enumerate(
    [("Lamp-positive", 5, 7, B), ("Lamp annotation-negative", 2, 5, U)]
):
    x = 0.72 + j * 4.48
    s.label(name.upper(), x, 2.31, 4.24)
    n1 = s.text(f"{a}/16", x, 2.79, 1.30, 0.65, 43, N, True)
    arr = s.arrow(x + 1.48, 3.09, x + 2.22, c)
    n2 = s.text(f"{b}/16", x + 2.36, 2.79, 1.47, 0.65, 43, N, True)
    s.text("Before", x, 3.57, 1.50, 0.27, 15, INK)
    s.text("After", x + 2.37, 3.57, 1.47, 0.27, 15, INK)
    s.beat(f"Reveal {name}: {a}/16 before and {b}/16 after.", n1, arr, n2)
s.text(
    "8 photos × 2 prompts per stratum; annotation-negative is not verified absence.",
    0.56,
    4.47,
    8.90,
    0.28,
    15,
    INK,
)
s.beat(
    "State the lack of selectivity and acknowledge collateral changes.",
    s.foot("Lamp reports increased in both groups; other labels changed too."),
)
s.note(
    "Equal visual emphasis for positive and annotation-negative strata.",
    "The fixed prototype was trained outside the evaluation photos. Forty non-lamp label instances were added across 32 prototype/baseline comparisons, and two correct labels were removed. This is exploratory.",
    "web_application/experiment_results/experiment-a7-v1-h100/README.md",
)
s = start(
    23,
    "LARGER EVALUATION",
    "A larger study still favored SVD",
    "200 evaluation photos; 400 pairs; 53 eligible pairs from 42 photos.",
)
chart(
    s,
    [
        ("Native copy", 41 / 53, "41/53", G),
        ("SVD25", 33 / 53, "33/53", B),
        ("J-OMP25", 14 / 53, "14/53", U),
        ("J-OLS25", 14 / 53, "14/53", U),
        ("Random", 1 / 53, "1/53", G),
    ],
    "GENERATED FOCAL REPORTS RECOVERED",
    "A slightly better fit did not improve J-Space behavioral recovery.",
    "Every bar compares the same 53 eligible image–prompt pairs.",
)
s.note(
    "State the full cohort and eligible subset before revealing results.",
    "200 photographs: 80 lamp, 60 dent, 60 scratch; no dent omissions qualified. No frozen final test was used.",
    "web_application/experiment_results/experiment-a8-v2/README.md",
)
s = start(
    24,
    "TRY POSITION-AWARE FITTING",
    "Changing positions did not close the gap",
    "Vary which positions fit the map; keep K=25 in the comparison.",
)
chart(
    s,
    [
        ("SVD reference", 0.4953, "49.53%", G),
        ("Original J-Space", 0.0757, "7.57%", B),
        ("Image to pooled", 0.0773, "7.73%", B),
        ("Image to prediction", 0.0591, "5.91%", U),
    ],
    "MEAN RETAINED ACTIVATION-CHANGE ENERGY",
    "Image to pooled was the best new variant; none reached the gate.",
    "200 geometry photos. Energy retention is not behavioral recovery.",
    maxv=0.5,
    gate=0.2,
)
s.note(
    "Specify the geometry metric before any numbers appear.",
    "Image→pooled was the best new position variant at 7.73%; image→prediction was the preregistered variant at 5.91%. SVD 49.53%, original J 7.57%. A matched A8/A9 retrospective comparison ruled out interpreting 6/9 as an independent improvement.",
    "web_application/experiment_results/experiment-a9-position-coverage/README.md",
)
s = start(
    25,
    "OPEN RESEARCH QUESTIONS",
    "Which part matters, and where?",
    "Two distinct follow-up comparisons; no verified endpoint here.",
)
for j, (top, head, a, b) in enumerate(
    [
        ("01  /  COMPONENT", "What carries the effect?", "J-Space component", "Matched remainder"),
        ("02  /  LOCATION", "Does placement matter?", "Target region", "Matched wrong region"),
    ]
):
    x = 0.69 + 4.54 * j
    objs = [
        s.label(top, x, 2.20, 4.02),
        s.text(head, x, 2.70, 4.24, 0.45, 26, N, True),
        s.text(a, x, 3.38, 4.24, 0.34, 20, N),
        s.text(b, x, 3.80, 4.24, 0.34, 20, N),
    ]
    s.beat("Introduce " + head.lower(), *objs)
s.beat(
    "Name the common requirement: compare matched edits and track side effects.",
    s.foot("A targeted change is useful only if the controls and collateral checks agree."),
)
s.note(
    "Two follow-up questions, not two measured outcomes.",
    "A10 and A11 have no verified final scientific endpoint in the reviewed records. The earlier A10 rerun was partial; do not present raw archive preservation as a result.",
    "docs/experiment-a10-remainder-v1.md; docs/experiment-a11-spatial-selectivity-plan.md",
)
s = start(
    26,
    "WHAT THIS MEANS FOR CCC",
    "From predictions to diagnosis",
    "Find omitted evidence. Locate it. Test what changes.",
)
for i, (label, desc) in enumerate(
    [
        ("Detect", "Find evidence missing\nfrom the report."),
        ("Diagnose", "Locate the layer, token\ngroup, or region."),
        ("Evaluate", "Test interventions and\nunintended effects."),
    ]
):
    x = 0.68 + 3.03 * i
    rst = [s.rect(x, 2.55, 0.74, 0.031, U), s.text(label, x, 2.90, 2.89, 0.63, 37, W, True)]
    rst.extend(
        s.text(v, x, 3.64 + j * 0.30, 2.86, 0.27, 18, SOFT) for j, v in enumerate(desc.split("\n"))
    )
    s.beat(f"Reveal {label.lower()} and connect it to the experimental journey.", *rst)
s.beat(
    "Close on diagnosis as a research capability, not a production-performance claim.",
    s.foot("A workflow for testing model failures before broader changes."),
)
s.note(
    "Return to the CCC dark network and the original problem: an answer can omit evidence.",
    "These studies establish diagnostic insights and candidate evaluation workflows, not validated production improvement or selective semantic control.",
)


def el(tag, parent=None, **attrs):
    e = OxmlElement("p:" + tag)
    for k, v in attrs.items():
        e.set(k, str(v))
    if parent is not None:
        parent.append(e)
    return e


def native(s):
    tr = el("transition", spd="med" if s.n in {2, 3, 5, 11, 16, 20, 26} else "fast", advClick=1)
    el("fade", tr)
    s.s._element.insert_element_before(tr, "p:extLst")
    if not s.beats:
        return
    t = el("timing")
    s.s._element.insert_element_before(t, "p:extLst")
    tl = el("tnLst", t)
    uid = iter(range(1, 10000))

    def ct(parent, **kw):
        return el("cTn", parent, id=next(uid), **kw)

    def cond(parent, delay):
        el("cond", el("stCondLst", parent), delay=delay)

    def target(parent, sid):
        el("spTgt", el("tgtEl", parent), spid=sid)

    root = ct(el("par", tl), dur="indefinite", restart="never", nodeType="tmRoot")
    seq = el("seq", el("childTnLst", root), concurrent=1, nextAc="seek")
    items = el("childTnLst", ct(seq, dur="indefinite", nodeType="mainSeq"))
    for _, beat in s.beats:
        outer = ct(el("par", items), fill="hold")
        cond(outer, "indefinite")
        inner = ct(el("par", el("childTnLst", outer)), fill="hold")
        cond(inner, 0)
        bunch = el("childTnLst", inner)
        for j, (ob, delay, seconds, kind, path) in enumerate(beat):
            sid = ob["shape"].shape_id
            ms = round(1000 * seconds)
            e = ct(
                el("par", bunch),
                presetID=22 if kind == "draw" else 10,
                presetClass="exit" if kind == "out" else "entr",
                presetSubtype=0,
                fill="hold",
                grpId=0,
                nodeType="clickEffect" if j == 0 else "withEffect",
            )
            cond(e, round(delay * 1000))
            children = el("childTnLst", e)

            def visibility(value, delay):
                node = el("set", children)
                b = el("cBhvr", node)
                c = ct(b, dur=1, fill="hold")
                cond(c, delay)
                target(b, sid)
                el("attrName", el("attrNameLst", b)).text = "style.visibility"
                el("strVal", el("to", node), val=value)

            if kind != "out":
                visibility("visible", 0)
            if path:
                pth = (
                    "M 0 0 "
                    + " ".join(f"L {x / 10:.6f} {y / 5.625:.6f}" for x, y in path[1:])
                    + " E"
                )
                m = el("animMotion", children, origin="layout", path=pth, pathEditMode="relative")
                b = el("cBhvr", m, additive="base")
                ct(b, dur=ms, fill="hold", accel=14000, decel=24000)
                target(b, sid)
                attrs = el("attrNameLst", b)
                el("attrName", attrs).text = "ppt_x"
                el("attrName", attrs).text = "ppt_y"
            if kind != "pulse":
                m = el(
                    "animEffect",
                    children,
                    transition="out" if kind == "out" else "in",
                    filter="wipe(right)" if kind == "draw" else "fade",
                )
                b = el("cBhvr", m)
                ct(b, dur=ms)
                target(b, sid)
            if kind in ("pulse", "out"):
                visibility("hidden", ms)
    for name, event in [("prevCondLst", "onPrev"), ("nextCondLst", "onNext")]:
        lst = el(name, seq)
        c = el("cond", lst, evt=event, delay=0)
        el("sldTgt", el("tgtEl", c))


for s in SC:
    native(s)
prs.save(FINAL)
assert sha256(BASE.read_bytes()).hexdigest() == source_hash
with ZipFile(FINAL) as z:
    assert z.testzip() is None
check = Presentation(FINAL)
assert len(check.slides) == 26
for s, v in zip(SC, check.slides):
    ids = {str(sh.shape_id) for sh in v.shapes}
    assert all(t.get("spid") in ids for t in v._element.iter(qn("p:spTgt"))), s.n
    tn = [t.get("id") for t in v._element.iter(qn("p:cTn"))]
    assert len(tn) == len(set(tn)), s.n
    assert len(
        [t for t in v._element.iter(qn("p:cTn")) if t.get("nodeType") == "clickEffect"]
    ) == len(s.beats), s.n
assert check.slides[1]._element.find(qn("p:timing")) is None
print("PowerPoint saved and reopened; 26 slides, all click targets valid.")

with (O / "J-Space-Storyboard.md").open("w") as f:
    f.write("# J-Space / CCC — Storyboard and replay guide\n\n")
    f.write(
        "Canvas: 10 × 5.625 in. Navy #0F2A55, blue #0097D6, orange #F26722, gray #697C86, white. Barlow regular/bold; CSS-independent fonts and license in animation-source/fonts. Light slides use CCC White/Gray Blank proportions, with the template’s full-color mark. Dark slides use the template’s original network and white mark. Candidate signals: cyan dog, peach cat, lavender wolf, green animal.\n\n"
    )
    f.write(
        "Major beats advance on click; all other events within that beat follow it. After each beat, wait until the audience has understood before advancing. Builds hold their final state; for a fresh replay, use Start from Current Slide rather than relying on the player’s backward-navigation cache. No automatic slide advance. The MP4 is a deterministic review of the same authored scenes, not a PowerPoint screen recording.\n\n"
    )
    f.write(
        "Source: build_showcase.py reads both local input decks and the tracked project-authored vehicle image. The original embedded clips remain in the source presentation; the polished slideshow uses editable content and native effects rather than playing a second timeline behind them. The brain is matted from the existing rendered clip and retains its native image detail. No CarDD photograph or logged quotation is presented as data without a cleared local source.\n\n"
    )
    for s in SC:
        f.write(f"## {s.n:02d} · {s.title}\nEntry: {s.entry}\n\n")
        for j, (name, _) in enumerate(s.beats, 1):
            f.write(f"{j}. {name}\n")
        f.write(f"\n{('Source: ' + s.refs) if s.refs else ''}\n\n")


def rgb(h):
    return tuple(bytes.fromhex(h))


@lru_cache(maxsize=1500)
def font(px, bold):
    return ImageFont.truetype(str(S / "fonts" / f"Barlow-{'Bold' if bold else 'Regular'}.ttf"), px)


@lru_cache(maxsize=280)
def rez(key, w, h):
    return picture(key).resize((w, h), Image.Resampling.LANCZOS)


def state(s, beat, t):
    values = {id(o): (1, 0, 0) for o in s.ob}
    for i, (_, entries) in enumerate(s.beats):
        for o, delay, dur, kind, path in entries:
            initial = kind == "out"
            if i > beat or i == beat and t < delay:
                values[id(o)] = (int(initial), 0, 0)
                continue
            frac = 1 if i < beat else min(1, (t - delay) / dur)
            k = frac * frac * (3 - 2 * frac)
            x = y = 0
            if path:
                ix = min(int(k * (len(path) - 1)), len(path) - 2)
                m = k * (len(path) - 1) - ix
                x, y = [path[ix][j] * (1 - m) + path[ix + 1][j] * m for j in range(2)]
            alpha = (
                (1 - k)
                if kind == "out"
                else k
                if kind in ("in", "draw")
                else min(1, frac * 9, (1 - frac) * 8)
            )
            values[id(o)] = (alpha, x, y)
    return values


OVER = []


def render(s, beat, t, scale):
    frame = Image.new(
        "RGBA", (scale * 10, round(scale * 5.625)), rgb(NIGHT if s.dark else s.bg) + (255,)
    )
    states = state(s, beat, t)
    for o in s.ob:
        a, dx, dy = states[id(o)]
        a = max(0, min(255, round(a * 255)))
        if not a:
            continue
        x, y, w, h = (round(z * scale) for z in (o["x"] + dx, o["y"] + dy, o["w"], o["h"]))
        mode = o["typ"]
        layer = frame if a == 255 else Image.new("RGBA", frame.size)
        pen = ImageDraw.Draw(layer)
        if mode == "pic":
            img = rez(o["key"], max(w, 1), max(h, 1))
            if a < 255:
                img = img.copy()
                img.putalpha(img.getchannel("A").point([v * a // 255 for v in range(256)]))
            frame.alpha_composite(img, (x, y))
            continue
        if mode == "line":
            if o.get("draw"):
                frac = max(0, min(1, (t - 1.24) / 0.51)) if beat == o["draw"] - 1 else 1
                count = max(2, round(frac * len(o["pts"])))
            else:
                count = len(o["pts"])
            pts = [(round((x + dx) * scale), round((y + dy) * scale)) for x, y in o["pts"][:count]]
            pen.line(
                pts,
                fill=rgb(o["c"]) + (a,),
                width=max(1, round(o["th"] * scale / 72)),
                joint="curve",
            )
        elif mode in ("oval", "rect"):
            f = pen.rectangle if mode == "rect" else pen.ellipse
            f((x, y, x + w - 1, y + h - 1), fill=rgb(o["c"]) + (a,))
        elif mode == "text":
            size = max(1, round(o["sz"] * scale / 72))
            runs = o["runs"]
            lengths = [font(size, b).getlength(part) for part, c, b in runs]
            width = sum(lengths)
            if width > w + 2 and (s.n, runs[0][0]) not in OVER:
                OVER.append((s.n, runs[0][0]))
            xx = x + ({"left": 0, "center": (w - width) / 2, "right": w - width}[o["align"]])
            for (part, c, b), length in zip(runs, lengths):
                pen.text((xx, y + h / 2), part, fill=rgb(c) + (a,), font=font(size, b), anchor="lm")
                xx += length
        if a < 255:
            frame.alpha_composite(layer)
    return frame.convert("RGB")


pages = [render(s, len(s.beats), 30, 144) for s in SC]
pages[0] = render(SC[0], -1, 0, 144)
pages[0].save(
    O / "J-Space-Static-Review.pdf",
    save_all=True,
    append_images=pages[1:],
    resolution=144,
    title="J-Space CCC — final slide states",
)
for page in range(2):
    sheet = Image.new("RGB", (1232, 1064), "#DDE5ED")
    painter = ImageDraw.Draw(sheet)
    for ii, slide in enumerate(pages[page * 15 : page * 15 + 15]):
        x = 12 + (ii % 3) * 408
        y = 12 + (ii // 3) * 210
        sheet.paste(slide.resize((352, 198), Image.Resampling.LANCZOS), (x, y))
        painter.text((x + 357, y + 178), str(page * 15 + ii + 1), font=font(12, True), fill=rgb(N))
    sheet.save(O / f"J-Space-Contact-{page + 1}.jpg", quality=87)
print("Text width warnings:", OVER)
assert not OVER, OVER

fps = 24
k = 96
mp4 = O / "J-Space-Motion-Preview.mp4"
enc = Popen(
    [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "960x540",
        "-framerate",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(mp4),
    ],
    stdin=PIPE,
)
assert enc.stdin is not None
pipe = enc.stdin
frames = 0
previous = None


def emit(im, n=1):
    global frames
    pipe.write(im.tobytes() * n)
    frames += n


for n in (1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 19, 22, 24, 26):
    s = SC[n - 1]
    first = render(s, -1, 0, k)
    if previous:
        for j in range(1, 9):
            emit(Image.blend(previous, first, j / 8))
    emit(first, 22 if n in {1, 3, 5} else 13)
    for b, (_, ops) in enumerate(s.beats):
        d = max(delay + secs for _, delay, secs, _, _ in ops)
        for j in range(round(d * fps) + 1):
            emit(render(s, b, j / fps, k))
        emit(render(s, b, d + 1, k), 12 if b < len(s.beats) - 1 else 23)
    previous = render(s, len(s.beats), 10, k)
pipe.close()
assert enc.wait() == 0
print(f"Rendered {frames} review frames at {fps} fps, {frames / fps:.2f} seconds, 26 static pages.")
