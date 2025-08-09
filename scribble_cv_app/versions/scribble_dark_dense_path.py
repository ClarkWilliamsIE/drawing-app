# scribble_cv_app/versions/scribble_dark_dense_path.py
import math, random
import numpy as np
from PIL import Image

VERSION_INFO = {
    "about": "One continuous Bezier scribble. Dark areas get short, frequent steps. Light areas get longer, sparser sweeps. Direction choices are biased toward darker regions."
}

PARAMS = {
    "segments":      {"label": "Bezier segments", "min": 200,   "max": 60000, "step": 100,  "default": 6000,
                      "help": "How many curve segments to draw in one continuous path."},

    "min_step":      {"label": "Min step px",     "min": 1.0,   "max": 50.0,  "step": 0.5,  "default": 6.0,
                      "help": "Shortest step length, used in dark zones."},
    "max_step":      {"label": "Max step px",     "min": 5.0,   "max": 300.0, "step": 1.0,  "default": 40.0,
                      "help": "Longest step length, used in light zones."},
    "light_step_pow":{"label": "Light step power","min": 0.5,   "max": 4.0,   "step": 0.05, "default": 1.4,
                      "help": "Shapes how quickly step length grows with lightness. Higher means much longer steps in highlights."},

    "candidates":    {"label": "Direction samples","min": 6,    "max": 64,    "step": 1,    "default": 20,
                      "help": "How many directions to test per step."},
    "darkness_exp":  {"label": "Darkness bias",   "min": 0.5,   "max": 6.0,   "step": 0.1,  "default": 2.0,
                      "help": "How strongly the scribble prefers darker targets."},
    "smoothness":    {"label": "Direction smoothing","min": 0.0,"max": 0.95,  "step": 0.05, "default": 0.7,
                      "help": "Blend between old and new heading. Higher means smoother curves and fewer sharp turns."},
    "ctrl_scale":    {"label": "Control handle factor","min": 0.1,"max": 2.0, "step": 0.05, "default": 0.65,
                      "help": "Length of Bezier handles as a fraction of the step length."},

    "stroke_width":  {"label": "Stroke width px", "min": 0.1,   "max": 3.0,   "step": 0.1,  "default": 0.5,
                      "help": "Final SVG stroke width."},
    "stroke_alpha":  {"label": "Stroke opacity",  "min": 0.1,   "max": 1.0,   "step": 0.05, "default": 1.0,
                      "help": "Opacity of the path. Lower can soften tones where the path overlaps."},
    "seed":          {"label": "Random seed",     "min": 0,     "max": 999999,"step": 1,    "default": 0,
                      "help": "Use zero for fresh randomness. Any other number for repeatable output."}
}

def _sample_bilinear(arr, x, y):
    h, w = arr.shape
    if x < 0 or y < 0 or x >= w - 1 or y >= h - 1:
        xi = int(min(max(x, 0), w - 1))
        yi = int(min(max(y, 0), h - 1))
        return arr[yi, xi]
    x0 = int(math.floor(x)); x1 = x0 + 1
    y0 = int(math.floor(y)); y1 = y0 + 1
    fx = x - x0; fy = y - y0
    v00 = arr[y0, x0]; v10 = arr[y0, x1]
    v01 = arr[y1, x0]; v11 = arr[y1, x1]
    return (v00 * (1 - fx) * (1 - fy)
          + v10 * fx * (1 - fy)
          + v01 * (1 - fx) * fy
          + v11 * fx * fy)

def generate(input_path, output_path, params):
    # read params
    segments   = int(params["segments"])
    min_step   = float(params["min_step"])
    max_step   = float(params["max_step"])
    step_pow   = float(params["light_step_pow"])
    K          = int(params["candidates"])
    dark_exp   = float(params["darkness_exp"])
    smooth     = float(params["smoothness"])
    ctrl_scale = float(params["ctrl_scale"])
    stroke_w   = float(params["stroke_width"])
    stroke_a   = float(params["stroke_alpha"])
    seed       = int(params["seed"])

    if seed > 0:
        random.seed(seed)

    # load grayscale and make darkness map in 0..1
    img = Image.open(input_path).convert("L")
    w, h = img.size
    gray = np.asarray(img, dtype=np.float32) / 255.0
    dmap = 1.0 - gray  # 0 white, 1 black

    # choose a dark biased starting point
    flat = dmap.flatten()
    weights = np.power(np.maximum(flat, 1e-6), max(0.001, dark_exp))
    if np.sum(weights) <= 0:
        weights = np.ones_like(weights)
    start_idx = random.choices(range(weights.size), weights=weights, k=1)[0]
    y0 = start_idx // w
    x0 = start_idx % w
    x = float(x0) + 0.5
    y = float(y0) + 0.5

    # initial direction
    theta = random.uniform(0, 2 * math.pi)
    prev_dir = np.array([math.cos(theta), math.sin(theta)], dtype=np.float32)

    # path commands
    cmds = [f"M {x:.2f},{y:.2f}"]

    for _ in range(segments):
        # compute local step length from local lightness
        d_local = float(_sample_bilinear(dmap, x, y))           # 0 to 1, 1 is dark
        light = max(0.0, 1.0 - d_local)                         # 0 dark, 1 light
        t = light ** step_pow                                   # shape the growth in light areas
        step = min_step + t * (max_step - min_step)

        # sample K candidate directions over the circle
        candidates = []
        weights_dir = []
        for i in range(K):
            a = 2 * math.pi * i / K + random.uniform(-math.pi / K, math.pi / K)
            dx = math.cos(a); dy = math.sin(a)
            nx = x + dx * step
            ny = y + dy * step

            # keep inside image by reflecting if needed
            if nx < 0 or nx >= w:
                dx = -dx
                nx = x + dx * step
            if ny < 0 or ny >= h:
                dy = -dy
                ny = y + dy * step

            # darkness at proposed location
            d_next = _sample_bilinear(dmap, nx, ny)
            # prefer darker and prefer alignment with previous direction
            align = max(0.0, dx * prev_dir[0] + dy * prev_dir[1])
            score = (d_next ** dark_exp) * (0.4 + 0.6 * align)
            candidates.append((dx, dy, nx, ny))
            weights_dir.append(max(1e-6, score))

        # pick a direction by weighted random choice
        idx = random.choices(range(K), weights=weights_dir, k=1)[0]
        dx, dy, nx, ny = candidates[idx]

        # blend headings for smoothness
        new_dir = np.array([dx, dy], dtype=np.float32)
        new_dir /= (np.linalg.norm(new_dir) + 1e-8)
        dir_blend = prev_dir * smooth + new_dir * (1.0 - smooth)
        if np.linalg.norm(dir_blend) < 1e-6:
            dir_blend = new_dir
        dir_blend /= (np.linalg.norm(dir_blend) + 1e-8)

        # Bezier handles along tangents
        c1x = x + prev_dir[0] * step * ctrl_scale
        c1y = y + prev_dir[1] * step * ctrl_scale
        c2x = nx - dir_blend[0] * step * ctrl_scale
        c2y = ny - dir_blend[1] * step * ctrl_scale

        cmds.append(f"C {c1x:.2f},{c1y:.2f} {c2x:.2f},{c2y:.2f} {nx:.2f},{ny:.2f}")

        # advance
        x, y = nx, ny
        prev_dir = dir_blend

    path_data = " ".join(cmds)

    # write SVG
    with open(output_path, "w") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">\n')
        f.write(f'<path d="{path_data}" stroke="black" stroke-opacity="{stroke_a:.3f}" fill="none" stroke-width="{stroke_w}"/>\n')
        f.write('</svg>\n')
