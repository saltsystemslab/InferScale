# /// script
# requires-python = ">=3.10"
# dependencies = ["pymupdf==1.28.2"]
# ///

from __future__ import annotations

import urllib.request
from pathlib import Path

import pymupdf

REPO = Path(__file__).resolve().parents[2]

PARAMETERS = {
    "paper": "https://arxiv.org/pdf/2607.27090v3",
    "figures": {
        "GPU-resident serving path": "docs/src/assets/paper/overview.svg",
        "Context-Window Encoding and Chunked RoPE": "docs/src/assets/paper/rope-encoding.svg",
        "Median serving latency on": "figures/paper/serving-latency.png",
        "Engine batch throughput on": "figures/paper/serving-throughput.png",
    },
    "margin": 4,
    "raster_width": 1650,
}


def main() -> None:
    paper = download(PARAMETERS["paper"])
    for caption, target in PARAMETERS["figures"].items():
        with pymupdf.open(stream=paper, filetype="pdf") as doc:
            page, box = locate(doc, caption)
            output = REPO / target
            if output.suffix == ".svg":
                output.write_text(vector(page, box), encoding="utf-8")
            else:
                output.write_bytes(raster(page, box))
            print(f"wrote {output}")


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "inferscale-docs"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def locate(doc: pymupdf.Document, caption: str) -> tuple[pymupdf.Page, pymupdf.Rect]:
    for page in doc:
        for box, text in captions(page):
            if caption in text:
                return page, figure_box(page, box)
    raise SystemExit(f"no figure caption contains {caption!r}")


def captions(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, str]]:
    found = []
    for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
        text = " ".join(text.split())
        if text.startswith(("Figure ", "Table ")):
            found.append((pymupdf.Rect(x0, y0, x1, y1), text))
    return found


def figure_box(page: pymupdf.Page, caption: pymupdf.Rect) -> pymupdf.Rect:
    margin = PARAMETERS["margin"]
    above = pymupdf.Rect(caption.x0 - margin, page.rect.y0, caption.x1 + margin, caption.y0)
    if any(above.contains(other) for other, _ in captions(page)):
        raise SystemExit(f"page {page.number + 1}: another float sits above the figure")
    marks = [drawing["rect"] for drawing in page.get_drawings()]
    marks += [pymupdf.Rect(word[:4]) for word in page.get_text("words")]
    box = pymupdf.Rect()
    for mark in marks:
        if above.contains(mark):
            box |= mark
    return box + (-margin, -margin, margin, margin)


def vector(page: pymupdf.Page, box: pymupdf.Rect) -> str:
    sheet = page.rect
    for strip in (
        pymupdf.Rect(sheet.x0, sheet.y0, sheet.x1, box.y0),
        pymupdf.Rect(sheet.x0, box.y1, sheet.x1, sheet.y1),
        pymupdf.Rect(sheet.x0, box.y0, box.x0, box.y1),
        pymupdf.Rect(box.x1, box.y0, sheet.x1, box.y1),
    ):
        page.add_redact_annot(strip, fill=False)
    page.apply_redactions(
        images=pymupdf.PDF_REDACT_IMAGE_NONE,
        graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED,
    )
    page.set_cropbox(box)
    return page.get_svg_image(text_as_path=True)


def raster(page: pymupdf.Page, box: pymupdf.Rect) -> bytes:
    page.set_cropbox(box)
    zoom = PARAMETERS["raster_width"] / box.width
    return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False).tobytes("png")


if __name__ == "__main__":
    main()
