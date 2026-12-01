"""The paper's figure style: the Editorial Neutral chart binding (editorial_data_viz.py, vendored from
the visualization-design skill) at print size, in Inter to match Figure 1.

Colors as the figures use them so far. These are habits that keep the figures consistent, not rules: a figure takes
whatever colors make it clearest (AGENTS.md, Figures).
  green  a reliable description (relevant with probability 1) and its prior
  pink   a description that may be irrelevant
  blue   demonstrations, and an ESS counted in them: Figure 1's bars, and what a trained learner (a network, a
         language model) attains in Figures 3 to 5
  gray   the Bayes-optimal predictor (dashed as a line), and everything without a role
Within one figure, color tells apart the series its legend names and nothing else. A quantity that an axis or a panel
title already shows (the reliability of a bar, of a panel) does not also get a color, and tick and title text stays
in ink. Green and pink are hard to tell apart with red-green color blindness (dataviz validator: Delta E 3.6, target
8), so where the two meet they also differ in something else: a label, a marker, or their order.
"""

import glob
import pathlib

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

import editorial_data_viz as ed
from editorial_data_viz import BLUE, GRAY, GREEN, MUTED, PINK, SPINE, SUBTLE, TEXT, soften_bar, style_axes  # noqa: F401

COLUMN, WIDE = 3.25, 6.75  # inches: one column, both columns of the ICML page
BAYES = dict(color=MUTED, lw=1.3, ls=(0, (4, 3)))  # the Bayes-optimal predictor, in every figure

def _truetype(otf):
    """Inter ships with CFF outlines; Matplotlib's Type 42 embedding expects TrueType ones, so a CFF font would land in
    the PDF's TrueType slot, which strict readers such as Acrobat reject. Convert once to TrueType, cached in fonts/."""
    out = pathlib.Path(__file__).parent / "fonts" / (pathlib.Path(otf).stem + ".ttf")
    if not out.exists():
        from fontTools.pens.cu2quPen import Cu2QuPen
        from fontTools.pens.ttGlyphPen import TTGlyphPen
        from fontTools.ttLib import TTFont, newTable

        font = TTFont(otf)
        order, glyphs = font.getGlyphOrder(), {}
        cff = font["CFF "].cff.topDictIndex[0].CharStrings
        for name in order:
            pen = TTGlyphPen(None)
            cff[name].draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
            glyphs[name] = pen.glyph()
        del font["CFF "]
        maxp = font["maxp"]
        maxp.tableVersion = 0x00010000
        for k in ("maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs", "maxStackElements",
                  "maxSizeOfInstructions", "maxComponentElements"):
            setattr(maxp, k, 0)
        maxp.maxZones = 1
        for tag in ("glyf", "loca", "head", "post"):
            if tag not in font:
                font[tag] = newTable(tag)
        font["loca"] = newTable("loca")
        font["glyf"] = newTable("glyf")
        font["glyf"].glyphOrder, font["glyf"].glyphs = order, glyphs
        font["head"].glyphDataFormat = 0
        post = font["post"]
        post.formatType, post.extraNames, post.mapping = 2.0, [], {}
        post.glyphOrder = order
        font.sfntVersion = "\x00\x01\x00\x00"
        out.parent.mkdir(exist_ok=True)
        font.save(out)
    return str(out)


for path in glob.glob("/usr/local/texlive/*/texmf-dist/fonts/opentype/public/inter/Inter-*.otf"):
    font_manager.fontManager.addfont(_truetype(path))


def use_style():
    """The binding's rc settings, with its screen sizes (tick 10, label 10.5, legend 9.5 px) scaled to print points."""
    ed.use_diagram_chart_style()
    mpl.rcParams.update({
        "font.size": 8, "axes.labelsize": 8.4, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.6,
        "mathtext.fontset": "custom", "mathtext.rm": "Inter", "mathtext.it": "Inter:italic", "mathtext.bf": "Inter:bold",
        "pdf.fonttype": 42, "legend.frameon": False, "axes.unicode_minus": True,
        "lines.solid_capstyle": "round", "errorbar.capsize": 0,
    })


def figure(ncols=1, width=COLUMN, height=2.1, **kw):
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), layout="constrained", **kw)
    return fig, axes


def panel_labels(axes, labels="abcdefg", titles=()):
    """(a), (b), ... at each panel's top-left, in ink at label size, quiet rather than bold; an optional short title follows in muted ink."""
    titles = list(titles) + [""] * len(axes)
    for ax, l, t in zip(axes, labels, titles):
        a = ax.annotate(f"({l})", (0, 1), xycoords="axes fraction", xytext=(0, 6), textcoords="offset points", ha="left", va="bottom", color=TEXT, fontsize=8.4)
        if t:
            ax.annotate(t, (1, 0), xycoords=a, xytext=(4, 0), textcoords="offset points", ha="left", va="bottom", color=MUTED, fontsize=8.4)


def save(fig, stem):
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.svg")
    plt.close(fig)
