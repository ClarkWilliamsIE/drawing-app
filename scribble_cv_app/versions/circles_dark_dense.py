# scribble_cv_app/versions/circles_dark_dense.py
import random, math
import numpy as np
from PIL import Image

VERSION_INFO = {
    "about": "Packed halftone circles, dark gets many small circles, light gets fewer large ones."
}

PARAMS = {
    "dot_count":   {"label": "Total dots", "min": 1000, "max": 120000, "step": 1000, "default": 20000,
                    "help": "How many circles to try to place, higher means denser result."},
    "min_radius":  {"label": "Min radius px", "min": 0.2, "max": 8.0, "step": 0.1, "default": 1.0,
                    "help": "Smallest circle size, used mainly in shadows."},
    "max_radius":  {"label": "Max radius px", "min": 2.0, "max": 40.0, "step": 0.5, "default": 10.0,
                    "help": "Largest circle size, used mainly in highlights."},
    "size_exp":    {"label": "Size curve power", "min": 0.5, "max": 3.0, "step": 0.05, "default": 1.2,
                    "help": "Maps lightness to size, higher exaggerates big circles in light areas."},
    "darkness_exp":{"label": "Density dark bias", "min": 0.5, "max": 5.0, "step": 0.1, "default": 2.0,
                    "help": "How strongly you prefer dark pixels as circle centers."},
    "jitter":      {"label": "Center jitter ratio", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.3,
                    "help": "Random offset within the circle, adds texture."},
    "min_spacing": {"label": "Extra gap px", "min": 0.0, "max": 20.0, "step": 0.5, "default": 0.0,
                    "help": "Required gap between circles, set to zero for allowed overlaps."},
    "opacity":     {"label": "Fill opacity", "min": 0, "max": 1.0, "step": 0.05, "default": 0,
                    "help": "Circle fill opacity, try 0.6 to 0.9 for softer print looks."},
    "stroke_width":{"label": "Stroke width px", "min": 0.0, "max": 2.0, "step": 0.1, "default": 0.0,
                    "help": "Outline thickness, zero means no outline."}
}

def generate(input_path, output_path, params):
    # ... same generate as before ...
    img = Image.open(input_path).convert("L")
    w, h = img.size
    gray = np.asarray(img, dtype=np.float32) / 255.0
    dmap = 1.0 - gray

    dot_count    = int(params["dot_count"])
    rmin         = float(params["min_radius"])
    rmax         = float(params["max_radius"])
    size_exp     = float(params["size_exp"])
    dark_exp     = float(params["darkness_exp"])
    jitter_ratio = float(params["jitter"])
    gap          = float(params["min_spacing"])
    opacity      = float(params["opacity"])
    stroke_w     = float(params["stroke_width"])

    flat = dmap.flatten()
    weights = np.power(np.maximum(flat, 1e-6), dark_exp)
    if np.sum(weights) <= 0:
        weights = np.ones_like(weights)
    picks = random.choices(range(flat.size), weights=weights, k=dot_count)

    cell_size = max(1.0, rmax + gap)
    grid = {}
    accepted = []

    def cell_coords(x, y): return int(x // cell_size), int(y // cell_size)
    def ok_to_place(cx, cy, r):
        if gap <= 0: return True
        gx, gy = cell_coords(cx, cy)
        for yy in range(gy - 1, gy + 2):
            for xx in range(gx - 1, gx + 2):
                for idx in grid.get((xx, yy), []):
                    px, py, pr = accepted[idx]
                    if (cx - px) ** 2 + (cy - py) ** 2 < (r + pr + gap) ** 2:
                        return False
        return True
    def add_to_grid(cx, cy, r):
        gx, gy = cell_coords(cx, cy)
        grid.setdefault((gx, gy), []).append(len(accepted) - 1)

    for idx in picks:
        y = idx // w
        x = idx % w
        cx, cy = x + 0.5, y + 0.5
        d = dmap[y, x]
        t = np.power(1.0 - d, size_exp)
        r = rmin + t * (rmax - rmin)
        if jitter_ratio > 0:
            ang = random.uniform(0, 2 * math.pi)
            rad = random.uniform(0, 1) ** 0.5 * r * jitter_ratio
            cx += math.cos(ang) * rad
            cy += math.sin(ang) * rad
        if cx < 0 or cx > w or cy < 0 or cy > h:
            continue
        if ok_to_place(cx, cy, r):
            accepted.append((cx, cy, r))
            add_to_grid(cx, cy, r)

    stroke_attr = f' stroke="black" stroke-width="{stroke_w}"' if stroke_w > 0 else ' stroke="none"'
    fa = f'{opacity:.3f}'
    circles = [f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="black" fill-opacity="{fa}"{stroke_attr}/>'
               for cx, cy, r in accepted]

    with open(output_path, "w") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">\n')
        f.write("\n".join(circles))
        f.write("\n</svg>\n")
