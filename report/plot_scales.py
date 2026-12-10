"""Plot the measured key scales against the post hoc additional-rotation prediction."""
import argparse
import csv
import gzip
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(fields, destination):
    points = {"installed": [], "owner": []}
    with gzip.open(fields, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["arm"] not in points or (row["kind"], row["field"]) != ("K", "scale"):
                continue
            expected = float(row["baseline_ref"])
            predicted = 100 * (float(row["forward_ref"]) / expected - 1)
            observed = 100 * (float(row["stored"]) / expected - 1)
            points[row["arm"]].append((predicted, observed))
    assert all(len(samples) == 2160 for samples in points.values())
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.65), sharex=True, sharey=True)
    for ax, (arm, title) in zip(axes, [("installed", "Installed writer"), ("owner", "Single writer")]):
        ax.plot([-23, 37], [-23, 37], color="#aaaaaa", linestyle="--", linewidth=0.8, zorder=1)
        ax.axhline(0, color="#646a6e", linewidth=0.7, zorder=1)
        x, y = zip(*points[arm])
        ax.scatter(x, y, s=7, alpha=0.63, linewidths=0, color="#28597d" if arm == "installed" else "#875027", zorder=2)
        ax.set_title(title, fontsize=9.6, loc="left", pad=3)
        ax.set(xlim=(-23,37), ylim=(-23,37), xticks=[-20,-10,0,10,20,30], yticks=[-20,-10,0,10,20,30])
        ax.tick_params(labelsize=8, length=2.5)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Observed scale error (%)", fontsize=9)
    fig.supxlabel("Predicted change in scale after a second rotation (%)", fontsize=9, y=0.035)
    fig.subplots_adjust(left=0.12, bottom=0.22, right=0.99, top=0.89, wspace=0.18)
    fig.savefig(destination, dpi=255, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fields", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    plot(args.fields, args.destination)
