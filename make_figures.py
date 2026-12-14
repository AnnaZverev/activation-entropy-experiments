"""Plot the CSV coordinates produced by verify.py, using Matplotlib only."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

from experiment_tables import BAND

ROOT = Path(__file__).resolve().parent
BLUE, RED, INK, SLATE, FILL = "#006990", "#bc4424", "#132c41", "#536574", "#c4d2da"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.labelsize": 12,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#a8b7c1",
    "xtick.color": SLATE, "ytick.color": SLATE, "axes.spines.top": False,
    "axes.spines.right": False, "svg.hashsalt": "activation-entropy",
    "axes.axisbelow": True, "legend.frameon": False, "axes.labelpad": 8,
})


def read(n):
    with (ROOT / "figures" / f"figure_{n}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def frame(title, subtitle):
    fig, ax = plt.subplots(figsize=(9.0, 5.85))
    fig.subplots_adjust(left=.095, bottom=.145, right=.965, top=.8)
    fig.text(.095, .917, title, size=17, weight="bold")
    fig.text(.095, .854, subtitle, size=11, color=SLATE)
    ax.set_ylabel("UG, бит")
    ax.grid(color="#e4ebef", linewidth=.8)
    ax.tick_params(length=0, pad=6)
    ax.axhline(0, color="#93a5b1", linewidth=1)
    return fig, ax


def chart_two(comparison=None):
    fig, ax = frame("Энтропия кодировщика и приращение на выходе LSTM",
                    "CIFAR-10, девять срезов. Для каждого среза приведено среднее по двум обучениям."
                    if comparison is None else "Предварительное сопоставление девяти срезов на CIFAR-10 с примерами ДАН")
    ax.set(xlim=(-11, 9), ylim=(-10, 11.5), xlabel=r"$H_E - \log_2(Td)$, бит")
    ax.set_xticks(range(-10, 9, 2))
    ax.set_yticks(range(-10, 11, 2))
    ax.axvline(0, color="#93a5b1", linewidth=1)
    x = [-11, 9]
    band = ax.fill_between(x, [-v - BAND for v in x], [-v for v in x],
                           color=FILL, label="Интервал для UG")
    rows = read(2) if comparison is None else comparison
    groups = [("MobileNetV2", BLUE, "o"), ("ViT-B/16", RED, "s"), ("ДАН", INK, "^")]
    markers = []
    for label, color, marker in groups:
        points = [r for r in rows if (r["series"] if r["source"] == "cifar10" else "ДАН") == label]
        if not points:
            continue
        markers.append(ax.scatter([float(r["x"]) for r in points], [float(r["UG"]) for r in points],
                                  s=52, c=color, marker=marker, edgecolor="white", linewidth=.8,
                                  zorder=4, label=label))
    ax.legend(handles=markers + [band], loc="lower left", bbox_to_anchor=(.014, .02),
              fontsize=10, facecolor="white", frameon=True, framealpha=.95, edgecolor="none")
    # Three ViT points nearly overlap on the common axes. Keep all original positions.
    zoom = ax.inset_axes([.675, .665, .295, .275])
    zoom.set_title("Блоки ViT-B/16", fontsize=10, loc="left", pad=6)
    zoom.set(xlim=(-10.24, -9.90), ylim=(9.84, 10.15))
    zoom.set_xticks([-10.2, -10.0], ["−10,2", "−10,0"])
    zoom.set_yticks([9.9, 10.1], ["9,9", "10,1"])
    zoom.tick_params(labelsize=9, length=0, pad=3)
    zoom.grid(color="white", linewidth=.8)
    x = [-10.24, -9.90]
    zoom.fill_between(x, [-v - BAND for v in x], [-v for v in x], color=FILL, zorder=-1)
    for row in rows:
        if row["case"] in {"vit_l5", "vit_l8", "vit_l11"}:
            pt = float(row["x"]), float(row["UG"])
            zoom.scatter(*pt, color=RED, marker="s", edgecolor="white", s=46, zorder=3)
            zoom.annotate(row["case"].split("_l")[1], pt, (7, 0), textcoords="offset points",
                          va="center", size=9, weight="bold")
    return fig


def chart_three():
    fig, ax = frame("Масштаб активаций и знак приращения энтропии",
                    "CIFAR-10, обученная LSTM. Каждая точка соответствует среднему по двум обучениям.")
    ax.set_xscale("log")
    ax.set(xlim=(.08, 12.5), ylim=(-9, 12), xlabel="Множитель c (логарифмическая шкала)")
    ax.xaxis.set_major_locator(FixedLocator([.1, .3, 1, 3, 10]))
    ax.set_xticklabels(["0,1", "0,3", "1", "3", "10"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(range(-8, 13, 2))
    rows = read(3)
    for cut, label, color, fmt in [
        ("mnv2_b3", "MobileNetV2, блок 3", BLUE, "o-"),
        ("vit_ln", "ViT-B/16, после LayerNorm", RED, "s--"),
    ]:
        xs = [float(r["c"]) for r in rows if r["cut"] == cut]
        ys = [float(r["UG"]) for r in rows if r["cut"] == cut]
        mobile = cut == "mnv2_b3"
        ax.plot(xs, ys, fmt, label=label, linewidth=2.1, color=color,
                markerfacecolor="white" if mobile else color, markeredgewidth=1.8 if mobile else .8,
                markersize=10 if mobile else 4.8, zorder=3)
        for i in [2, 3]:
            text = f"{ys[i]:.2f}".replace(".", ",").replace("-", "−")
            ax.annotate(text, (xs[i], ys[i]), (-10, 11) if mobile else (10, -12),
                        textcoords="offset points", color=color, size=10, weight="bold",
                        ha="right" if mobile else "left", va="center",
                        bbox={"facecolor": "white", "pad": 1.4, "edgecolor": "none"})
    ax.legend(loc="upper left", bbox_to_anchor=(.01, .98), fontsize=11, handlelength=3,
              frameon=True, framealpha=.96, edgecolor="none")
    return fig


def reference_points(path, out):
    """Add separately supplied historical examples to a private comparison."""
    import math
    with path.open(encoding="utf-8-sig", newline="") as src:
        extra = list(csv.DictReader(src))
    points = read(2)
    for row in extra:
        t, d = int(row["T"]), int(row["d"])
        x = float(row["H_E"]) - math.log2(t * d)
        points.append(dict(source="DAN", series=row["model"], case=row["domain"],
                           T=t, d=d, H_E=row["H_E"], x=f"{x:.12f}", UG=row["UG"]))
    with (out / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=points[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(points)
    save(chart_two(points), out, "comparison")


def save(fig, out, stem):
    fig.savefig(out / f"{stem}.png", dpi=180)
    svg = out / f"{stem}.svg"
    fig.savefig(svg, metadata={"Date": None})
    # Normalize Matplotlib path whitespace and platform-specific line endings.
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_bytes("".join(line.rstrip() + "\n" for line in lines).encode("utf-8"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    parser.add_argument("--reference", type=Path,
                        help="Optional separate comparison CSV with model,domain,T,d,H_E,UG")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.reference:
        reference_points(args.reference, args.out)
    else:
        save(chart_two(), args.out, "figure_2")
        save(chart_three(), args.out, "figure_3")


if __name__ == "__main__":
    main()
