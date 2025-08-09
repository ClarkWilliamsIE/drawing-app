import math, random
import numpy as np
from PIL import Image

PARAMS = {
    "segments": {"label": "Bezier segments", "min": 100, "max": 30000, "step": 100, "default": 4000},
    "min_step": {"label": "Min step px", "min": 2, "max": 50, "step": 1, "default": 6},
    "max_step": {"label": "Max step px", "min": 5, "max": 200, "step": 1, "default": 30},
    "candidates": {"label": "Direction samples", "min": 4, "max": 64, "step": 1, "default": 16},
    "darkness_exp": {"label": "Darkness bias", "min": 0.5, "max": 6.0, "step": 0.1, "default": 2.0},
    "smoothness": {"label": "Direction smoothing", "min": 0.0, "max": 0.95, "step": 0.05, "default": 0.6},
    "ctrl_scale": {"label": "Control handle factor", "min": 0.1, "max": 2.0, "step": 0.05, "default": 0.6},
    "stroke_width": {"label": "SVG stroke width", "min": 0.1, "max": 2.0, "step": 0.1, "default": 0.4},
    "seed": {"label": "Random seed", "min": 0, "max": 999999, "step": 1, "default": 0}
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
    segments = int(params["segments"])
    min_step = float(params["min_step"])
    max_step = float(params["max_step"])
    K = int(params["candidates"])
    darkness_exp = float(params["darkness_exp"])
    smoothness = float(params["smoothness"])
    ctrl_scale = float(params["ctrl_scale"])
    stroke_w = float(params["stroke_width"])
    seed = int(params["seed"])

    if seed > 0:
        random.seed(seed)

    img = Image.open(input_path).convert("L")
    w, h = img.size
    gray = np.asarray(img, dtype=np.float32) / 255.0
    dmap = 1.0 - gray

    flat = dmap.flatten()
    weights = flat ** max(0.001, darkness_exp)
    if np.sum(weights) <= 0:
        weights = np.ones_like(weights)
    start_idx = random.choices(range(weights.size), weights=weights, k=1)[0]
    y0 = start_idx // w
    x0 = start_idx % w
    x = float(x0) + 0.5
    y = float(y0) + 0.5

    theta = random.uniform(0, 2 * math.pi)
    prev_dir = np.array([math.cos(theta), math.sin(theta)], dtype=np.float32)

    cmds = [f"M {x:.2f},{y:.2f}"]

    for _ in range(segments):
        step = random.uniform(min_step, max_step)

        weights_dir = []
        candidates = []
        for i in range(K):
            a = 2 * math.pi * i / K + random.uniform(-math.pi / K, math.pi / K)
            dx = math.cos(a); dy = math.sin(a)
            px = x + dx * step
            py = y + dy * step

            if px < 0 or px >= w:
                dx = -dx
                px = x + dx * step
            if py < 0 or py >= h:
                dy = -dy
                py = y + dy * step

            dark = _sample_bilinear(dmap, px, py)
            dir_align = max(0.0, dx * prev_dir[0] + dy * prev_dir[1])
            score = (dark ** darkness_exp) * (0.5 + 0.5 * dir_align)
            candidates.append((dx, dy, px, py))
            weights_dir.append(max(1e-6, score))

        idx = random.choices(range(K), weights=weights_dir, k=1)[0]
        dx, dy, nx, ny = candidates[idx]

        new_dir = np.array([dx, dy], dtype=np.float32)
        new_dir /= (np.linalg.norm(new_dir) + 1e-8)
        dir_blend = prev_dir * smoothness + new_dir * (1.0 - smoothness)
        if np.linalg.norm(dir_blend) < 1e-6:
            dir_blend = new_dir
        dir_blend /= (np.linalg.norm(dir_blend) + 1e-8)

        c1x = x + prev_dir[0] * step * ctrl_scale
        c1y = y + prev_dir[1] * step * ctrl_scale
        c2x = nx - dir_blend[0] * step * ctrl_scale
        c2y = ny - dir_blend[1] * step * ctrl_scale

        cmds.append(f"C {c1x:.2f},{c1y:.2f} {c2x:.2f},{c2y:.2f} {nx:.2f},{ny:.2f}")

        x, y = nx, ny
        prev_dir = dir_blend

    path_data = " ".join(cmds)

    with open(output_path, "w") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">\n')
        f.write(f'<path d="{path_data}" stroke="black" fill="none" stroke-width="{stroke_w}"/>\n')
        f.write('</svg>\n')
