#!/usr/bin/env python3
"""Publish the paper figures: web-size copies in figures/ and the gallery of the website.

    python3 scripts/build_site.py [FIGURES_DIR]       (default: results/paper/figures)

Run scripts/reproduce_paper.sh first. For every figure of FIGURES_DIR this script

* writes a web-size copy in figures/ and in docs/papers/flat-square-mobius/figures/
  (PNG: composited on white and halved in size; SVG: copied as is); the JSON indexes
  of FIGURES_DIR are copied as they are;
* regenerates docs/papers/flat-square-mobius/gallery.html and docs/sitemap.xml.

Standard library only (the PNG codec below handles the 8-bit RGBA files written by
flatmobius_figures).
"""
import itertools
import shutil
import struct
import sys
import zlib
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs"
PAPER = SITE / "papers/flat-square-mobius"
BASE = "https://pierreguilbertf.github.io/FlatSquareMobius/"

MATHJAX = ('<script>window.MathJax={tex:{inlineMath:[["$","$"],["\\\\(","\\\\)"]],'
           'displayMath:[["$$","$$"],["\\\\[","\\\\]"]]}};</script>\n'
           '  <script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>')

# Captions of the paper. LaTeX between dollars is rendered by MathJax (the same source
# is rendered by GitHub in README.md).
CAPTIONS = {
    "figure_03_defect_eigenvalues": (
        "Figure 3", "Eigenvalues of $D_0$ for $R = L = 0.1$. The smaller eigenvalue $\\lambda_1$ ranges "
        "from $0.08706$ to $0.87663$, while $\\lambda_2 = 1 - L^2 = 0.99$ everywhere."),
    "figure_05_phases": (
        "Figure 5", "Level curves of the four phases in (19) for $s = 1/4$. The orange curves correspond "
        "to level zero for $\\psi_0$, $\\psi_1$ and $\\psi_2$, and to level $1/2$ for $\\psi_3$."),
    "figure_07_full_strip": (
        "Figure 7", "The full strip. Only the corrugation associated with $\\psi_3$ is resolved at this "
        "scale. The coloured outline marks the first patch in Figure 8."),
}
for j in range(4):
    CAPTIONS[f"figure_06_psi{j}"] = (
        f"Figure 6, $\\psi_{j}$", f"Individual corrugation of the initial embedding $\\phi_0$ for the phase "
        f"$\\psi_{j}$ in (19).")
# Phases drawn in each enlargement (stage_zooms.json gives the status of every wave).
ZOOM_PHASES = ["3", "3", "3", "30", "30", "301", "301", "3012"]
for k in range(1, 9):
    listed = ", ".join(f"$\\psi_{j}$" for j in ZOOM_PHASES[k - 1])
    CAPTIONS[f"figure_08_zoom_{k}"] = (
        f"Figure 8, panel {k}", "Successive enlargements by a factor of 12, from left to right and top to bottom. "
        f"Each outline marks the next patch. Phases drawn here: {listed}; they include corrugations visible "
        "only as a bend. The corrugations of $\\psi_0$, $\\psi_1$ and $\\psi_2$ are first resolved in "
        "panels 4, 6 and 8, respectively.")


# ------------------------------------------------------------------ PNG codec --
def read_png(path):
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    pos, idat, header = 8, [], None
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        tag, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif tag == b"IDAT":
            idat.append(body)
    width, height, depth, colour, _, _, interlace = header
    assert depth == 8 and colour in (2, 6) and interlace == 0, "only 8-bit RGB/RGBA, not interlaced"
    channels = 4 if colour == 6 else 3
    stride = width * channels
    raw = zlib.decompress(b"".join(idat))
    rows, previous = [], bytearray(stride)
    for y in range(height):
        kind = raw[y * (stride + 1)]
        line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        if kind == 1:  # Sub: one running sum per channel
            for c in range(channels):
                line[c::channels] = bytes(itertools.accumulate(line[c::channels], lambda a, b: (a + b) & 255))
        elif kind == 2:  # Up
            line = bytearray((a + b) & 255 for a, b in zip(line, previous))
        elif kind in (3, 4):  # Average, Paeth
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                up = previous[i]
                upleft = previous[i - channels] if i >= channels else 0
                if kind == 3:
                    predictor = (left + up) // 2
                else:
                    p = left + up - upleft
                    pa, pb, pc = abs(p - left), abs(p - up), abs(p - upleft)
                    predictor = left if pa <= pb and pa <= pc else (up if pb <= pc else upleft)
                line[i] = (line[i] + predictor) & 255
        rows.append(line)
        previous = line
    return width, height, channels, rows


def to_white_rgb(rows, channels):
    """Composite straight-alpha RGBA rows on white; returns rows of [r, g, b] lists."""
    out = []
    for row in rows:
        if channels == 3:
            out.append([list(row[c::3]) for c in range(3)])
            continue
        alpha = row[3::4]
        out.append([[(v * a + 255 * (255 - a)) // 255 for v, a in zip(row[c::4], alpha)] for c in range(3)])
    return out


def halve(rows):
    """2 x 2 box filter."""
    result = []
    for y in range(0, len(rows) - 1, 2):
        top, bottom = rows[y], rows[y + 1]
        channels = []
        for c in range(3):
            summed = [a + b for a, b in zip(top[c], bottom[c])]
            channels.append(bytes((summed[x] + summed[x + 1] + 2) >> 2 for x in range(0, len(summed) - 1, 2)))
        result.append(channels)
    return result


def write_png(path, rows):
    height, width = len(rows), len(rows[0][0])
    raw = bytearray()
    for r, g, b in rows:
        line = bytearray(width * 3)
        line[0::3], line[1::3], line[2::3] = r, g, b
        filtered = bytearray(line)  # Sub filter
        for c in range(3):
            filtered[3 + c::3] = bytes((x - y) & 255 for x, y in zip(line[3 + c::3], line[c::3]))
        raw += b"\x01" + filtered

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))


def web_copy(source, destinations):
    if source.suffix == ".svg":
        for destination in destinations:
            shutil.copyfile(source, destination / source.name)
        return
    width, height, channels, rows = read_png(source)
    rows = to_white_rgb(rows, channels)
    if width >= 1400:
        rows = halve(rows)
    else:
        rows = [[bytes(c) for c in row] for row in rows]
    for destination in destinations:
        write_png(destination / source.name, rows)


# ------------------------------------------------------------------ gallery --
def gallery(names):
    cards = []
    for name in names:
        label, caption = CAPTIONS[name]
        file = next(PAPER.joinpath("figures").glob(name + ".*")).name
        cards.append(
            f'      <figure class="figure-card" id="{name}">\n'
            f'        <a class="figure-image" href="figures/{file}">'
            f'<img loading="lazy" src="figures/{file}" alt="{escape(label.replace("$", ""))}"></a>\n'
            f'        <figcaption>{escape(label, quote=False)}. {escape(caption, quote=False)}\n'
            f'          <span class="figure-links"><a href="figures/{file}">Full-size image</a></span>'
            f'</figcaption>\n      </figure>')
    page = f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Figure gallery — Flat Square Möbius Strip</title>
  <meta name="description" content="Figures 3, 5, 6, 7 and 8 of A Four-Phase Construction of a C¹ Isometric Embedding of the Flat Square Möbius Strip.">
  <link rel="canonical" href="{BASE}papers/flat-square-mobius/gallery.html">
  <link rel="stylesheet" href="../../styles.css">
  {MATHJAX}
</head>
<body>
  <a class="skip" href="#main">Skip to content</a>
  <main id="main" class="gallery">
    <nav aria-label="Breadcrumb"><a href="../../">Publications</a> · <a href="./">Abstract and citation</a> · <a href="paper.pdf">PDF</a></nav>
    <h1 class="paper-title">Flat Square Möbius Strip</h1>
    <h2>Figure gallery</h2>
    <p>Browse the {len(cards)} figures computed by this repository, with the captions of the paper. Select an image to view it at full size. Figures 1, 2 and 4 (illustrations and third-party images) are in the paper only.</p>
    <p>Figures by Pierre Guilbert, licensed under CC BY 4.0. Please credit the author and paper when reusing or adapting a figure. Web-size copies; <code>scripts/reproduce_paper.sh</code> regenerates the full-resolution originals with a transparent background.</p>
    <div class="figure-grid">
{chr(10).join(cards)}
    </div>
  </main>
  <footer>Pierre Guilbert · <a href="./">Abstract and citation</a> · <a href="https://github.com/PierreGuilbertF/FlatSquareMobius">Source repository</a></footer>
</body>
</html>
'''
    (PAPER / "gallery.html").write_text(page)


def sitemap():
    urls = ["", "papers/flat-square-mobius/", "papers/flat-square-mobius/gallery.html"]
    (SITE / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "".join(f"  <url><loc>{BASE}{u}</loc></url>\n" for u in urls) + "</urlset>\n")


def main():
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/paper/figures"
    destinations = [ROOT / "figures", PAPER / "figures"]
    for destination in destinations:
        destination.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in source.iterdir() if p.suffix in (".png", ".svg") and p.stem in CAPTIONS)
    if not files:
        sys.exit(f"no paper figure found in {source}; run scripts/reproduce_paper.sh first")
    for file in files:
        web_copy(file, destinations)
        print("web copy:", file.name)
    for index in source.glob("*.json"):
        for destination in destinations:
            shutil.copyfile(index, destination / index.name)
        print("copy:", index.name)
    gallery(sorted(p.stem for p in files))  # file names follow the figure numbers
    sitemap()
    print(f"Wrote {len(files)} figures, gallery.html and sitemap.xml")


if __name__ == "__main__":
    main()
