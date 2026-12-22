"""Turn raw detections into what a person looks at: an annotated image and a short summary."""

from __future__ import annotations

from collections import defaultdict

from PIL import Image, ImageDraw, ImageFont

from .model import Detection

# Colour-blind friendly palette (Okabe-Ito), one colour per class, stable across runs.
PALETTE = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]


def colour_for(label: str, names: list[str]) -> str:
    # str hash() is randomized per process, so unknown labels use a deterministic checksum instead
    index = names.index(label) if label in names else sum(map(ord, label))
    return PALETTE[index % len(PALETTE)]


def annotate(image: Image.Image, detections: list[Detection], names: list[str]) -> Image.Image:
    """Copy of the image with a labelled box per detection. The input is not modified."""
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    width = max(2, round(min(out.size) / 250))
    font = ImageFont.load_default()
    for d in detections:
        colour = colour_for(d.label, names)
        draw.rectangle(d.box, outline=colour, width=width)
        text = f"{d.label} {d.confidence:.0%}"
        tx0, ty0, tx1, ty1 = draw.textbbox((0, 0), text, font=font)
        x, y = d.box[0], max(0.0, d.box[1] - (ty1 - ty0) - 4)
        draw.rectangle((x, y, x + (tx1 - tx0) + 6, y + (ty1 - ty0) + 4), fill=colour)
        draw.text((x + 3, y + 2), text, fill="black", font=font)
    return out


def summarize(detections: list[Detection], image_size: tuple[int, int]) -> dict:
    """Per damage type: how many, highest confidence, and share of the image covered by boxes."""
    image_area = float(image_size[0] * image_size[1]) or 1.0
    groups: dict[str, list[Detection]] = defaultdict(list)
    for d in detections:
        groups[d.label].append(d)
    return {
        "damage_found": bool(detections),
        "by_type": {
            label: {
                "count": len(ds),
                "max_confidence": round(max(d.confidence for d in ds), 3),
                "area_pct": round(100.0 * sum(d.area for d in ds) / image_area, 2),
            }
            for label, ds in sorted(groups.items())
        },
    }
