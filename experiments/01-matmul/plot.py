#!/usr/bin/env python3
"""把 matmul 的输出画成对比图（GFLOPS 柱状图）。

用法：./matmul 1024 3 | tee results/run.txt
      python3 plot.py results/run.txt results/matmul_gflops.png
"""
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse(path):
    rows = []
    with open(path) as f:
        for line in f:
            m = re.match(r"(\S+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)x", line)
            if m:
                rows.append((m.group(1), float(m.group(2)),
                             float(m.group(3)), float(m.group(4))))
    return rows


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "results/run.txt"
    dst = sys.argv[2] if len(sys.argv) > 2 else "results/matmul_gflops.png"
    rows = parse(src)
    if not rows:
        sys.exit(f"在 {src} 里没解析到结果行")

    names = [r[0] for r in rows]
    gflops = [r[2] for r in rows]
    speedup = [r[3] for r in rows]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, gflops, color=["#b0b0b0", "#4c78a8", "#54a24b",
                                        "#f58518", "#e45756"])
    for bar, g, s in zip(bars, gflops, speedup):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{g:.1f} GFLOPS\n{s:.1f}x", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("GFLOPS")
    ax.set_title("Matrix multiplication optimization ladder (double)")
    ax.set_ylim(0, max(gflops) * 1.25)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(dst, dpi=150)
    print(f"已保存 {dst}")


if __name__ == "__main__":
    main()
