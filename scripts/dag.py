import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8.5, "text.hinting": "no_hinting"})
fig, ax = plt.subplots(figsize=(7.6, 4.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
B = {}
def box(k, x, y, w, h, txt, ls="-", lw=0.9, fc="white", bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec="black", lw=lw, ls=ls))
    ax.text(x, y, txt, ha="center", va="center", fontweight="bold" if bold else "normal", linespacing=1.25)
    B[k] = (x, y, w, h)
def side(k, s, off=0.0):
    x, y, w, h = B[k]
    return {"r": (x + w / 2, y + off), "l": (x - w / 2, y + off), "t": (x + off, y + h / 2), "b": (x + off, y - h / 2)}[s]
def arr(p, q, ls="-", lw=0.9, color="black", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=lw, ls=ls, color=color, shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}"))
def line(pts, lw=0.9):
    xs, ys = zip(*pts); ax.plot(xs, ys, color="black", lw=lw, solid_capstyle="butt")

# common causes group
ax.add_patch(FancyBboxPatch((0.5, 9.5), 27, 41, boxstyle="round,pad=0,rounding_size=1.5", fc="none", ec="0.45", lw=0.8, ls=(0, (4, 3))))
ax.text(1.5, 51.2, "Common causes", ha="left", va="bottom", color="0.25", fontstyle="italic")
box("oral", 14, 43, 24, 9, "Lifetime oral disease,\ntooth loss, dental care\n(unmeasured)", ls="--")
box("conf", 14, 30, 24, 9, "Age, sex, education\n(socioeconomic position;\nmeasured, adjusted for)")
box("hlth", 14, 17, 24, 9, "Prior general health\nand comorbidity\n(partly unmeasured)", ls="--")
# baseline column
box("E", 44, 40, 21, 7, "Chewing difficulty\n(2006 baseline)", lw=1.6, bold=True)
box("FI", 44, 20, 21, 7, "Baseline frailty index\n(adjusted for)", fc="#e3e3e3")
box("S", 44, 5, 21, 6, "Restriction: index\n<0.25 at entry", fc="#e3e3e3")
# follow-up
box("N", 67, 51, 19, 7, "Diet and nutrition\n(unmeasured)", ls="--")
box("Y", 88, 40, 21, 7, "Incident frailty\n(index ≥0.25)", lw=1.6, bold=True)
box("D", 88, 20, 21, 7, "Death before frailty\n(competing event)")

# common causes -> E and FI (from the group edge)
arr((27.5, 40), side("E", "l")); arr((27.5, 20), side("FI", "l"))
# common causes -> Y and D (orthogonal routes above and below)
line([(22, 50.5), (22, 58), (92, 58)]); arr((92, 58), side("Y", "t", 4))
line([(22, 9.5), (22, 0.3), (88, 0.3)]); arr((88, 0.3), side("D", "b"))
# exposure paths
arr(side("E", "r"), side("Y", "l"), lw=1.6)
arr(side("E", "t", 5), (67 - 9.5, 51))
arr(side("N", "r"), side("Y", "t", -5))
# pre-baseline pathway and conditioning
arr(side("E", "b"), side("FI", "t"), ls=(0, (3, 2)))
ax.text(45.5, 30, "before\n2006", ha="left", va="center", fontsize=8, color="0.2")
arr(side("FI", "b"), side("S", "t"))
arr(side("FI", "r", 2), side("Y", "b", -6)); arr(side("FI", "r", -1), side("D", "l", -1))
ax.text(66.5, 39.2, "association conditional\non baseline frailty index", ha="center", va="top", fontsize=8, color="0.2", rotation=0)
fig.savefig("fig/FigureS1_DAG.tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
from PIL import Image                                   # RGB without the alpha channel that matplotlib adds
with Image.open("fig/FigureS1_DAG.tiff") as im: rgb = im.convert("RGB")
rgb.save("fig/FigureS1_DAG.tiff", compression="tiff_lzw", dpi=(600, 600))
fig.savefig("fig/FigureS1_DAG_hi.png", dpi=600, bbox_inches="tight"); fig.savefig("fig/FigureS1_DAG.png", dpi=170, bbox_inches="tight")
print("ok")
