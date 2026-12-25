"""Render the figures of the SimpleFold2 paper to PNG.

The paper (arXiv:2612.08478) is licensed CC BY 4.0, so its figures may be reused with
credit and a note of the changes (here: cropped out of the page).

Each figure is found by its caption ("Figure N"): the crop runs from the bottom of the
text block above the figure down to the top of the caption, across the text column. That
keeps vector plots sharp and needs no hand-tuned rectangles.

    python bench/extract_figures.py --pdf <paper.pdf> --out docs/figures

Needs PyMuPDF: pip install pymupdf (imported only when a figure is actually cut, so --help works
without it).
"""

from __future__ import annotations

import argparse
from pathlib import Path

# output name -> (page counted from 1, caption prefix)
FIGURES = {
    "fig2_architecture": (5, "Figure 2"),
    "fig3_results": (7, "Figure 3"),
    "fig5_openbind_scaling": (9, "Figure 5"),
    "fig10_integrator": (18, "Figure 10"),
    "fig14_assemblies": (21, "Figure 14"),
}

PAD = 4.0  # points of white space kept around the crop


def figure_rect(page, caption_prefix: str) -> pymupdf.Rect:
    """The drawn area that belongs to the figure whose caption starts with ``caption_prefix``.

    The caption fixes the bottom. Body prose above it fixes the top, so a figure earlier on
    the page is not pulled in. Between those the crop is the union of the vector drawings and
    the images, widened to hold the text drawn inside the figure (axis labels, panel titles).
    """
    import pymupdf

    blocks = [b for b in page.get_text("blocks") if b[6] == 0]  # text blocks only
    blocks.sort(key=lambda b: b[1])

    caption = next((b for b in blocks if " ".join(b[4].split()).startswith(caption_prefix)), None)
    if caption is None:
        raise SystemExit(f"{caption_prefix!r} not found on page {page.number + 1}")
    cap_top = caption[1]

    # body prose: a wide block of running text, not an axis label inside a plot
    top = page.rect.y0
    for b in blocks:
        text = " ".join(b[4].split())
        if b is caption or b[3] > cap_top:
            continue
        if len(text) > 300 and (b[2] - b[0]) > 300:
            top = max(top, b[3])

    drawn = [d["rect"] for d in page.get_drawings()]
    for img in page.get_images(full=True):
        try:
            drawn.append(page.get_image_bbox(img))
        except ValueError:
            continue

    box = None
    for r in drawn:
        if r.is_empty or r.is_infinite:
            continue
        if r.y1 > cap_top + 1 or r.y0 < top - 1:
            continue
        box = r if box is None else (box | r)
    if box is None:  # no vector art found: fall back to everything between the bounds
        box = pymupdf.Rect(page.rect.x0, top, page.rect.x1, cap_top)

    # text drawn inside the figure (axis labels, legends) often sticks out of the art
    for b in blocks:
        if b is caption or b[3] > cap_top or b[1] < top:
            continue
        label = pymupdf.Rect(b[0], b[1], b[2], b[3])
        if label.y0 >= box.y0 - 30 and label.y1 <= box.y1 + 30:
            box = box | label

    box = box + (-PAD, -PAD, PAD, PAD)
    return box & page.rect


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out", default="docs/figures")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    import pymupdf

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(args.pdf)
    matrix = pymupdf.Matrix(args.dpi / 72.0, args.dpi / 72.0)

    for name, (page_no, prefix) in FIGURES.items():
        page = doc[page_no - 1]
        clip = figure_rect(page, prefix)
        pix = page.get_pixmap(matrix=matrix, clip=clip)
        path = out / f"{name}.png"
        pix.save(path)
        print(f"{path}  {pix.width}x{pix.height}  from {clip}")


if __name__ == "__main__":
    main()
