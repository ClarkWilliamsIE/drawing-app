# scribble_cv_app/versions/beziers_dark_dense.py
import math, random
import numpy as np
from PIL import Image

VERSION_INFO = {
    "about": "Cubic Beziers with halftone style density. Dark areas get many short curves, light areas get fewer long sweeps."
}

PARAMS = {
    "curve_count":  {"label": "Total curves",      "min": 1000,  "max": 120000, "step": 1000, "default": 30000,
                     "help": "How many Bezier segments to place across the image."},
    "min_radius":   {"label": "Min radius px",     "min": 0.5,   "max": 20.0,   "step": 0.1,  "default": 2.0,
                     "help": "Shortest half length of a curve, mainly used in shadows."},
    "max_radius":   {"label": "Max radius px",     "min": 5.0,   "max": 200.0,  "step": 1.0,  "default": 60.0,
                     "help": "Longest half length of a curve, mainly used in highlights."},
    "size_exp":     {"label": "Size curve power",  "min": 0.5,   "max": 3.0,    "step": 0.05, "default": 1.2,
                     "help": "Maps lightness to curve size. Higher exaggerates big sweeps in light areas."},
    "darkness_exp": {"label": "Density dark bias", "min": 0.5,   "max": 5.0,    "step": 0.1,  "default": 2.0,
                     "help": "How strongly you prefer dark pixels when choosing curve centers."},
    "center_jitter":{"label": "Center jitter",     "min": 0.0,   "max": 1.0,    "step": 0.05, "default": 0.25,
                     "help": "Random offset of curve centers up to r * this value."},
    "ctrl_jitter":  {"label": "Control jitter",    "min": 0.0,   "max": 1.0,    "step": 0.05, "default": 0.3,
                     "help": "Extra randomness on control points as a fraction of r."},
    "stroke_width": {"label": "Stroke width px",   "min": 0.1,   "max": 2.0,    "step": 0.1,  "default": 0.5,
                     "help": "Final SVG stroke width."},
    "stroke_alpha": {"label": "Stroke opacity",    "min": 0.1,   "max": 1.0,    "step": 0.05, "default": 1.0,
                     "help": "Opacity of the stroke. Lower gives softer tones when curves overlap."},
    "seed":         {"label": "Random seed",       "min": 0,     "max": 999999, "step": 1,    "default": 0,
                     "help": "Use zero for fresh randomness. Any other number for repeatable output."}
}

def generate(input_path, output_path, params):
    # read params
    curve_count  = int(params["curve_count"])
    rmin         = float(params["min_radius"])
    rmax         = float(params["max_radius"])
    size_exp     = float(params["size_exp"])
    dark_exp     = float(params["darkness_exp"])
    center_jit   = float(params["center_jitter"])
    ctrl_jit     = float(params["ctrl_jitter"])
    stroke_w     = float(params["stroke_width"])
    stroke_a     = float(params["stroke_alpha"])
    seed         = int(params["seed"])

    if seed > 0:
        random.seed(seed)

    # load grayscale, build darkness in 0..1
    img = Image.open(input_path).convert("L")
    w, h = img.size
    gray = np.asarray(img, dtype=np.float32) / 255.0
    dmap = 1.0 - gray  # 0 white, 1 black

    # density weighting like circles version
    flat = dmap.flatten()
    weights = np.power(np.maximum(flat, 1e-6), dark_exp)
    if np.sum(weights) <= 0:
        weights = np.ones_like(weights)

    # choose centers by darkness
    picks = random.choices(range(flat.size), weights=weights, k=curve_count)

    cmds = []
    # build many tiny cubic Beziers, then join into one path string
    for idx in picks:
        y = idx // w
        x = idx % w

        # base center inside pixel
        cx = x + 0.5
        cy = y + 0.5
        d = dmap[y, x]

        # size mapping, small in dark, large in light
        # t from lightness, not darkness
        t = np.power(1.0 - d, size_exp)
        r = rmin + t * (rmax - rmin)

        # jitter the center inside a disk
        if center_jit > 0:
            ang = random.uniform(0, 2 * math.pi)
            rad = (random.random() ** 0.5) * r * center_jit
            cx += math.cos(ang) * rad
            cy += math.sin(ang) * rad

        # pick an orientation
        theta = random.uniform(0, 2 * math.pi)
        dx = r * math.cos(theta)
        dy = r * math.sin(theta)

        # endpoints
        x0, y0 = cx - dx, cy - dy
        x3, y3 = cx + dx, cy + dy

        # perpendicular for control baseline
        perp = theta + math.pi * 0.5
        # control offsets sit half way to ends plus jitter
        base = 0.5 * r
        j = ctrl_jit * r
        c1x = cx + base * math.cos(perp) + random.uniform(-j, j)
        c1y = cy + base * math.sin(perp) + random.uniform(-j, j)
        c2x = cx - base * math.cos(perp) + random.uniform(-j, j)
        c2y = cy - base * math.sin(perp) + random.uniform(-j, j)

        # move and curve
        cmds.append(f"M {x0:.2f},{y0:.2f} C {c1x:.2f},{c1y:.2f} {c2x:.2f},{c2y:.2f} {x3:.2f},{y3:.2f}")

    path_data = " ".join(cmds)

    # write SVG, one path element for speed
    with open(output_path, "w") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">\n')
        f.write(f'  <path d="{path_data}" stroke="black" stroke-opacity="{stroke_a:.3f}" fill="none" stroke-width="{stroke_w}"/>\n')
        f.write('</svg>\n')
