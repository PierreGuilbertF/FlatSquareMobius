#!/usr/bin/env python3
"""Figures 3 and 6 of the paper as SVG (Python standard library only).

    python3 scripts/paper_figures.py [OUTPUT_DIR]      (default: results/paper/figures)

Figure 3  eigenvalues of the initial metric defect D_0 for R = L = 0.1;
Figure 6  level curves of the four phases (19) for s = 1/4.

Both use the coordinates of the paper: u along the strip, v across, with the
identification T(u, v) = (u + 1, 1 - v). (The C++ code swaps the two names.)
Figures 7, 8 and 9 are rendered by `flatmobius_figures`.
"""
import base64
import math
import struct
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Initial band of Section 2.2 (Figure 3) and slope of the phases (Figure 6).
R_FIG3 = L_FIG3 = 0.1
S = 0.25

PALETTE = [(68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37)]
ORANGE = "#e8850c"
TEAL = "#1d6f78"


# ---------------------------------------------------------------- Figure 3 --
def defect_eigenvalues(u, v, radius=R_FIG3, width=L_FIG3):
    """Eigenvalues (smaller, larger) of D_0 = I - G_0 at (u, v)."""
    ell = width * (v - 0.5)
    g_uu = 4 * math.pi ** 2 * ((radius + ell * math.cos(math.pi * u)) ** 2 + ell ** 2 / 4)
    g_vv = width ** 2
    return tuple(sorted((1 - g_uu, 1 - g_vv)))


def colour(value):
    """Piecewise-linear palette on [0, 1] (viridis-like)."""
    value = min(max(value, 0.0), 1.0) * (len(PALETTE) - 1)
    i = min(int(value), len(PALETTE) - 2)
    t = value - i
    return tuple(round(a + t * (b - a)) for a, b in zip(PALETTE[i], PALETTE[i + 1]))


def png_rgb(rows):
    """Encode rows of (r, g, b) tuples as a PNG."""
    height, width = len(rows), len(rows[0])
    raw = b"".join(b"\x00" + bytes(c for pixel in row for c in pixel) for row in rows)

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def figure_3(path):
    size = 240  # heat map resolution per panel
    panels, lo, hi = [], math.inf, -math.inf
    for index in (0, 1):
        rows = []
        for r in range(size):  # top row = v = 1
            v = 1 - (r + 0.5) / size
            rows.append([defect_eigenvalues((c + 0.5) / size, v)[index] for c in range(size)])
        values = [x for row in rows for x in row]
        lo, hi = min(lo, min(values)), max(hi, max(values))
        panels.append(rows)
    # extrema of the smaller eigenvalue, attained at the corners u in {0, 1}, v in {0, 1}
    smaller = [defect_eigenvalues(u / 400, v / 400)[0] for u in range(401) for v in range(401)]
    exact_low, exact_high = min(smaller), max(smaller)
    lam2 = defect_eigenvalues(0.3, 0.7)[1]
    print(f"Figure 3: lambda_1 in [{exact_low:.5f}, {exact_high:.5f}], lambda_2 = {lam2:.2f}")

    side, gap, left, top = 330, 110, 70, 60
    width, height = left + 2 * side + gap + 150, top + side + 75
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
           f'viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           f'font-family="Helvetica, Arial, sans-serif" font-size="14">',
           '<rect width="100%" height="100%" fill="white"/>']
    stops = "".join(f'<stop offset="{i / (len(PALETTE) - 1):.2f}" stop-color="rgb{c}"/>'
                    for i, c in enumerate(reversed(PALETTE)))
    out.append(f'<defs><linearGradient id="bar" x1="0" y1="0" x2="0" y2="1">{stops}</linearGradient></defs>')
    titles = ["λ<tspan baseline-shift=\"sub\" font-size=\"70%\">1</tspan> (smaller eigenvalue)",
              "λ<tspan baseline-shift=\"sub\" font-size=\"70%\">2</tspan> = 1 − L²"]
    for index, rows in enumerate(panels):
        x0 = left + index * (side + gap)
        image = png_rgb([[colour((x - 0.0) / 1.0) for x in row] for row in rows])
        data = base64.b64encode(image).decode()
        out.append(f'<image x="{x0}" y="{top}" width="{side}" height="{side}" preserveAspectRatio="none" '
                   f'xlink:href="data:image/png;base64,{data}"/>')
        out.append(f'<rect x="{x0}" y="{top}" width="{side}" height="{side}" fill="none" stroke="#333"/>')
        out.append(f'<text x="{x0 + side / 2}" y="{top - 18}" text-anchor="middle">{titles[index]}</text>')
        for tick in (0, 0.5, 1):
            x = x0 + tick * side
            y = top + (1 - tick) * side
            out.append(f'<line x1="{x}" y1="{top + side}" x2="{x}" y2="{top + side + 5}" stroke="#333"/>')
            out.append(f'<text x="{x}" y="{top + side + 21}" text-anchor="middle">{tick:g}</text>')
            out.append(f'<line x1="{x0 - 5}" y1="{y}" x2="{x0}" y2="{y}" stroke="#333"/>')
            out.append(f'<text x="{x0 - 9}" y="{y + 5}" text-anchor="end">{tick:g}</text>')
        out.append(f'<text x="{x0 + side / 2}" y="{top + side + 45}" text-anchor="middle" font-style="italic">u</text>')
        out.append(f'<text x="{x0 - 45}" y="{top + side / 2}" text-anchor="middle" font-style="italic" '
                   f'transform="rotate(-90 {x0 - 45} {top + side / 2})">v</text>')
    bar_x = left + 2 * side + gap + 10
    out.append(f'<rect x="{bar_x}" y="{top}" width="18" height="{side}" fill="url(#bar)" stroke="#333"/>')
    for tick in (0, 0.25, 0.5, 0.75, 1):
        y = top + (1 - tick) * side
        out.append(f'<line x1="{bar_x + 18}" y1="{y}" x2="{bar_x + 23}" y2="{y}" stroke="#333"/>')
        out.append(f'<text x="{bar_x + 28}" y="{y + 5}">{tick:g}</text>')
    out.append(f'<text x="{width / 2}" y="{height - 12}" text-anchor="middle" font-size="12" fill="#444">'
               f'R = L = 0.1; λ₁ ranges from {exact_low:.5f} to {exact_high:.5f}.</text>')
    out.append("</svg>")
    path.write_text("\n".join(out))


# ---------------------------------------------------------------- Figure 6 --
def level_curve(j, level, samples=240):
    """Runs of points (u, v) in the unit square on the level set psi_j = level."""
    runs, run = [], []
    for i in range(samples + 1):
        u = i / samples
        v = 0.5 + level - S / math.pi * math.sin(math.pi * u + 2 * math.pi * j / 3) if j < 3 else None
        if j == 3:
            return [[(level, 0.0), (level, 1.0)]] if 0 <= level <= 1 else []
        if 0 <= v <= 1:
            run.append((u, v))
        elif run:
            runs.append(run)
            run = []
    if run:
        runs.append(run)
    return runs


def figure_6(path):
    side, gap, left, top = 220, 55, 55, 55
    width, height = left + 4 * side + 3 * gap + 25, top + side + 70
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
           f'width="{width}" height="{height}" font-family="Helvetica, Arial, sans-serif" font-size="14">',
           '<rect width="100%" height="100%" fill="white"/>']
    for j in range(4):
        x0 = left + j * (side + gap)
        out.append(f'<rect x="{x0}" y="{top}" width="{side}" height="{side}" fill="#f1f7f7" stroke="#333"/>')
        out.append(f'<clipPath id="c{j}"><rect x="{x0}" y="{top}" width="{side}" height="{side}"/></clipPath>')
        special = 0.5 if j == 3 else 0.0
        for i in range(-5, 6):
            level = i / 10 + (0.5 if j == 3 else 0.0)
            colour_, weight = (ORANGE, 2.6) if abs(level - special) < 1e-12 else (TEAL, 1.0)
            for run in level_curve(j, level):
                points = " ".join(f"{x0 + u * side:.2f},{top + (1 - v) * side:.2f}" for u, v in run)
                out.append(f'<polyline points="{points}" fill="none" stroke="{colour_}" '
                           f'stroke-width="{weight}" clip-path="url(#c{j})"/>')
        for tick in (0, 0.5, 1):
            x, y = x0 + tick * side, top + (1 - tick) * side
            out.append(f'<text x="{x}" y="{top + side + 20}" text-anchor="middle" font-size="12">{tick:g}</text>')
            out.append(f'<text x="{x0 - 8}" y="{y + 4}" text-anchor="end" font-size="12">{tick:g}</text>')
        out.append(f'<text x="{x0 + side / 2}" y="{top - 16}" text-anchor="middle" font-size="16" font-style="italic">'
                   f'ψ<tspan baseline-shift="sub" font-size="70%">{j}</tspan></text>')
        out.append(f'<text x="{x0 + side / 2}" y="{top + side + 42}" text-anchor="middle" font-style="italic">u</text>')
        out.append(f'<text x="{x0 - 38}" y="{top + side / 2}" text-anchor="middle" font-style="italic" '
                   f'transform="rotate(-90 {x0 - 38} {top + side / 2})">v</text>')
    out.append(f'<text x="{width / 2}" y="{height - 8}" text-anchor="middle" font-size="12" fill="#444">'
               f's = 1/4. Orange: level 0 for ψ₀, ψ₁, ψ₂ and level 1/2 for ψ₃.</text>')
    out.append("</svg>")
    path.write_text("\n".join(out))


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/paper/figures"
    out.mkdir(parents=True, exist_ok=True)
    figure_3(out / "figure_03_defect_eigenvalues.svg")
    figure_6(out / "figure_06_phases.svg")
    print(f"Wrote Figures 3 and 6 to {out}")


if __name__ == "__main__":
    main()
