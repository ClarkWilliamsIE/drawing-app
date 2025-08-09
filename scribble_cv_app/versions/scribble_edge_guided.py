import math, random
import numpy as np
from PIL import Image
import cv2  # edge guidance

VERSION_INFO = {
    "about": "Continuous Bezier scribble that locks onto edges and dark areas, so facial features stay sharp."
}

PARAMS = {
    "segments":       {"label": "Bezier segments",       "min": 200,  "max": 40000, "step": 100,  "default": 6000,
                       "help": "How many steps to draw. Higher means more detail."},
    "min_step":       {"label": "Min step px",           "min": 2,    "max": 50,    "step": 1,    "default": 6,
                       "help": "Smallest move per segment. Limits tight turns."},
    "max_step":       {"label": "Max step px",           "min": 5,    "max": 200,   "step": 1,    "default": 30,
                       "help": "Largest move per segment. Bigger swoops when higher."},
    "candidates":     {"label": "Direction samples",     "min": 6,    "max": 64,    "step": 1,    "default": 20,
                       "help": "Angles tested each step. Higher improves quality, slower."},

    "darkness_exp":   {"label": "Dark bias power",       "min": 0.5,  "max": 6.0,   "step": 0.1,  "default": 2.0,
                       "help": "How strongly dark pixels attract the path."},
    "edge_weight":    {"label": "Edge weight",           "min": 0.0,  "max": 4.0,   "step": 0.05, "default": 1.2,
                       "help": "How strongly edges attract the path."},
    "edge_sharp":     {"label": "Edge sharpness",        "min": 0.5,  "max": 4.0,   "step": 0.1,  "default": 1.5,
                       "help": "Raises strong edges over weak texture."},

    "step_dark":      {"label": "Step shrink in dark",   "min": 0.0,  "max": 1.0,   "step": 0.05, "default": 0.5,
                       "help": "Reduce step length in dark zones (more detail)."},
    "step_edge":      {"label": "Step shrink on edge",   "min": 0.0,  "max": 1.0,   "step": 0.05, "default": 0.7,
                       "help": "Reduce step length near edges (more detail)."},

    "smoothness":     {"label": "Direction smoothing",   "min": 0.0,  "max": 0.95,  "step": 0.05, "default": 0.7,
                       "help": "Keep heading similar between steps."},
    "ctrl_scale":     {"label": "Control handle factor", "min": 0.1,  "max": 2.0,   "step": 0.05, "default": 0.6,
                       "help": "Bezier handle length relative to step."},
    "stroke_width":   {"label": "SVG stroke width",      "min": 0.1,  "max": 2.0,   "step": 0.1,  "default": 0.4,
                       "help": "Final line thickness."},
    "seed":           {"label": "Random seed",           "min": 0,    "max": 999999,"step": 1,    "default": 0,
                       "help": "Set for repeatable results (0 means random)."}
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
    # sliders
    segments    = int(params["segments"])
    min_step    = float(params["min_step"])
    max_step    = float(params["max_step"])
    K           = int(params["candidates"])
    darkness_p  = float(params["darkness_exp"])
    edge_w      = float(params["edge_weight"])
    edge_sharp  = float(params["edge_sharp"])
    step_dark   = float(params["step_dark"])
    step_edge   = float(params["step_edge"])
    smoothness  = float(params["smoothness"])
    ctrl_scale  = float(params["ctrl_scale"])
    stroke_w    = float(params["stroke_width"])
    seed        = int(params["seed"])

    if seed > 0:
        random.seed(seed)

    # read grayscale
    im = Image.open(input_path).convert("L")
    w, h = im.size
    gray = np.asarray(im, dtype=np.float32) / 255.0
    dmap = 1.0 - gray                               # 0 white, 1 black

    # edge maps from OpenCV
    # Scharr gives stronger, cleaner gradients than Sobel
    gx = cv2.Scharr((gray * 255).astype(np.uint8), cv2.CV_32F, 1, 0)
    gy = cv2.Scharr((gray * 255).astype(np.uint8), cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx * gx + gy * gy)
    if np.max(mag) > 0:
        mag = mag / (np.max(mag) + 1e-6)            # 0 to 1
    # edge tangent direction is perpendicular to gradient
    # gradient angle:
    grad_ang = np.arctan2(gy + 1e-12, gx + 1e-12)   # radians
    # tangent angle:
    tan_ang = grad_ang + math.pi * 0.5

    # start in a dark biased spot
    flat = dmap.flatten()
    weights = np.power(np.maximum(flat, 1e-6), max(0.001, darkness_p))
    if np.sum(weights) <= 0:
        weights = np.ones_like(weights)
    start_idx = random.choices(range(weights.size), weights=weights, k=1)[0]
    y0 = start_idx // w
    x0 = start_idx % w
    x = float(x0) + 0.5
    y = float(y0) + 0.5

    # initial direction, try to align with local edge tangent if any
    ta = _sample_bilinear(tan_ang, x, y)
    if np.isnan(ta):
        ta = random.uniform(0, 2 * math.pi)
    theta = float(ta)
    prev_dir = np.array([math.cos(theta), math.sin(theta)], dtype=np.float32)

    cmds = [f"M {x:.2f},{y:.2f}"]

    # helper to evaluate a candidate step
    def candidate_score(cx, cy, dx, dy, step_len):
        px = cx + dx * step_len
        py = cy + dy * step_len
        # reflect off borders
        if px < 0 or px >= w:
            dx = -dx
            px = cx + dx * step_len
        if py < 0 or py >= h:
            dy = -dy
            py = cy + dy * step_len

        # lookahead sampling (a few taps along the mini line)
        taps = 4
        s_dark = 0.0
        s_edge = 0.0
        for t in range(1, taps + 1):
            tt = t / taps
            qx = cx + dx * step_len * tt
            qy = cy + dy * step_len * tt
            s_dark += _sample_bilinear(dmap, qx, qy)
            s_edge += _sample_bilinear(mag,  qx, qy)

        s_dark /= taps
        s_edge = (s_edge ** edge_sharp)

        # prefer alignment with local edge tangent at the destination
        tan_a = _sample_bilinear(tan_ang, px, py)
        align_tan = 0.5
        if not np.isnan(tan_a):
            tx = math.cos(tan_a); ty = math.sin(tan_a)
            align_tan = max(0.0, dx * tx + dy * ty)  # 0 to 1

        # base attraction by darkness and edges
        base = (s_dark ** darkness_p) * (1.0 + edge_w * s_edge)
        # encourage flowing with the last heading
        forward = max(0.0, dx * prev_dir[0] + dy * prev_dir[1])
        # blend with tangent alignment
        flow = 0.5 * forward + 0.5 * align_tan

        return max(1e-6, base * (0.5 + 0.5 * flow)), px, py

    for _ in range(segments):
        # compute adaptive step length at current location
        here_dark = _sample_bilinear(dmap, x, y)
        here_edge = _sample_bilinear(mag,  x, y)
        shrink = 1.0 - step_dark * here_dark - step_edge * here_edge
        shrink = max(0.15, min(1.0, shrink))
        step_len = min_step + (max_step - min_step) * shrink

        # sample K directions on the circle
        weights_dir = []
        candidates = []
        for i in range(K):
            # angle proposals around full circle, slightly jittered
            a = 2 * math.pi * i / K + random.uniform(-math.pi / K, math.pi / K)
            dx = math.cos(a); dy = math.sin(a)
            score, px, py = candidate_score(x, y, dx, dy, step_len)
            candidates.append((dx, dy, px, py))
            weights_dir.append(score)

        # pick a direction by probability
        idx = random.choices(range(K), weights=weights_dir, k=1)[0]
        dx, dy, nx, ny = candidates[idx]

        # blend heading for smoothness
        new_dir = np.array([dx, dy], dtype=np.float32)
        new_dir /= (np.linalg.norm(new_dir) + 1e-8)
        dir_blend = prev_dir * smoothness + new_dir * (1.0 - smoothness)
        if np.linalg.norm(dir_blend) < 1e-6:
            dir_blend = new_dir
        dir_blend /= (np.linalg.norm(dir_blend) + 1e-8)

        # Bezier control handles along incoming and outgoing tangents
        c1x = x + prev_dir[0] * step_len * ctrl_scale
        c1y = y + prev_dir[1] * step_len * ctrl_scale
        c2x = nx - dir_blend[0] * step_len * ctrl_scale
        c2y = ny - dir_blend[1] * step_len * ctrl_scale

        cmds.append(f"C {c1x:.2f},{c1y:.2f} {c2x:.2f},{c2y:.2f} {nx:.2f},{ny:.2f}")

        # advance
        x, y = nx, ny
        prev_dir = dir_blend

    path_data = " ".join(cmds)
    with open(output_path, "w") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">\n')
        f.write(f'<path d="{path_data}" stroke="black" fill="none" stroke-width="{stroke_w}"/>\n')
        f.write('</svg>\n')
