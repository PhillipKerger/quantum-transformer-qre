"""Regenerate the two vector figures from the published 5090 summaries.

Run with Python 3.10+ and reportlab 4. No model, network or GPU is needed.
"""
import csv
from math import log10
from pathlib import Path

from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INK, GRID = "#182932", "#CDD5DC"
BLUE, ORANGE, TEAL = "#174F80", "#B94816", "#007564"


def data(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def pdf(name):
    page = canvas.Canvas(str(HERE / name), pagesize=(480, 188), invariant=1)
    page.setTitle(name.split(".")[0].capitalize())
    page.setLineJoin(1)
    return page


def label(c, x, y, s, align="left", size=9, bold=False, color=INK):
    c.setFillColor(HexColor(color))
    c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    {"left": c.drawString, "right": c.drawRightString,
     "center": c.drawCentredString}[align](x, y, s)


def line(c, x1, y1, x2, y2, color=GRID, width=0.45, dash=()):
    c.setLineWidth(width)
    c.setDash(list(dash))
    c.setStrokeColor(HexColor(color))
    c.line(x1, y1, x2, y2)
    c.setDash()


def marker(c, x, y, color, kind):
    c.setStrokeColor(HexColor(color))
    c.setFillColor(HexColor(color))
    c.setLineWidth(1)
    if kind == "ring":
        c.circle(x, y, 3.5)
    elif kind == "square":
        c.rect(x-2, y-2, 4, 4, fill=1, stroke=0)
    else:
        c.circle(x, y, 2.1, fill=1, stroke=0)


def panel(c, idx, title, xs, xlabel, ticks, scale, shaded=False):
    x0 = 33 + 238*idx
    x1 = x0 + 198
    bottom, top = 35, 149

    def x(i):
        return x0 + 6 + (x1-x0-12)*i/(len(xs)-1)

    def y(v):
        return bottom + scale(v)*(top-bottom)

    if shaded:
        c.setFillColor(HexColor("#E3F2F0"))
        c.rect(x0, bottom, x(3)-x0, top-bottom, fill=1, stroke=0)
    label(c, x0, 157, title, size=10, bold=True)
    for value, tick in ticks:
        line(c, x0, y(value), x1, y(value))
        label(c, x0-5, y(value)-3, tick, "right", 8.4)
    line(c, x0, bottom, x1, bottom, INK, .6)
    for i, s in enumerate(xs):
        line(c, x(i), bottom-3, x(i), bottom, INK)
        label(c, x(i), bottom-13, s, "center", 8.2)
    label(c, (x0+x1)/2, 6, xlabel, "center", 9)
    return x, y


def curve(c, x, y, values, color, kind, dash=()):
    points = [(x(i), y(float(v))) for i, v in enumerate(values)]
    for (a, b), (d, e) in zip(points, points[1:]):
        line(c, a, b, d, e, color, 1.35, dash)
    for a, b in points:
        marker(c, a, b, color, kind)


def key(c, x, text, color, kind, dash=()):
    line(c, x, 178, x+18, 178, color, 1.25, dash)
    marker(c, x+9, 178, color, kind)
    label(c, x+23, 175, text, size=9)


def retrieval():
    rows = [r for r in data("boundary_5090/results/summary.csv")
            if r["task"] == "aligned"]
    page = pdf("retrieval.pdf")
    key(page, 65, "Exact softmax", BLUE, "dot")
    key(page, 199, "Linear approximation", ORANGE, "ring", (3, 2))
    key(page, 357, "Mean", TEAL, "square", (1, 2))
    ticks = [(v/100, f"{v}%") for v in [0, 25, 50, 75, 100]]
    a, b = panel(page, 0, "A   Retrieval at 256 tokens",
                 ["1/8", "1/4", "1/2", "1", "2", "4", "8", "16", "32"],
                 "Score row norm", ticks, lambda v: v*.95, True)
    radii = ["R0125", "R025", "R05", "R1", "R2", "R4", "R8", "R16", "R32"]
    series = {r["rule"]: r for r in rows if r["group"] == "radius"
              and r["n"] == "256" and r["inference"] == "exact"}
    assert len(series) == len(radii)
    for i, rule in enumerate(radii):
        r = series[rule]
        line(page, a(i), b(float(r["accuracy_min"])),
             a(i), b(float(r["accuracy_max"])), BLUE, .9)
    curve(page, a, b, [series[r]["accuracy"] for r in radii], BLUE, "dot")
    lengths = ["64", "128", "256", "512", "1024"]
    a, b = panel(page, 1, "B   Retrieval after amplification", lengths,
                 "Visible tokens", ticks, lambda v: v*.95)
    for method, color, symbol, dash in [
            ("exact", BLUE, "dot", ()), ("taylor", ORANGE, "ring", (3, 2)),
            ("mean", TEAL, "square", (1, 2))]:
        s = {r["n"]: r for r in rows if r["group"] == "escape"
             and r["rule"] == "SSgain" and r["inference"] == method}
        assert sorted(s, key=int) == lengths
        curve(page, a, b, [s[n]["accuracy"] for n in lengths], color, symbol, dash)
    page.save()


def predictions():
    page = pdf("predictions.pdf")
    key(page, 63, "Original model", BLUE, "dot")
    key(page, 199, "Mean", TEAL, "square", (1, 2))
    key(page, 307, "Linear approximation", ORANGE, "ring", (3, 2))
    for idx, (model, folder) in enumerate([
            ("A   Qwen3-4B-Base", "qwen_5090/scale"),
            ("B   Gemma 4 E4B", "gemma_5090")]):
        rows = sorted([r for r in data(folder + "/results/quality.csv")
                       if r["mode"] == "norm"], key=lambda r: int(r["n"]))
        assert [int(r["n"]) for r in rows] == [2**k for k in range(8, 15)]
        ticks = [(10**(-i), s) for i, s in enumerate(
            ["1", "0.1", "0.01", "0.001", "0.0001"])]
        x, y = panel(page, idx, model, ["256", "512", "1k", "2k", "4k", "8k", "16k"],
                     "Input tokens (1k = 1,024)", ticks,
                     lambda v: (log10(v)+4.6)/4.77)
        for field, color, kind, dash in [
                ("tv_native", BLUE, "dot", ()), ("tv_mean", TEAL, "square", (1, 2)),
                ("tv_linear", ORANGE, "ring", (3, 2))]:
            curve(page, x, y, [r[field] for r in rows], color, kind, dash)
    page.save()


if __name__ == "__main__":
    retrieval()
    predictions()
