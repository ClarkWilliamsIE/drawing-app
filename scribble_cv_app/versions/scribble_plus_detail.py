# versions/scribble_plus_detail.py
import math, random
import numpy as np
from PIL import Image
import cv2

VERSION_INFO = {
    "about": "Two pass render. Base scribble, then many short edge aligned detail strokes. Detail can be face only."
}

PARAMS = {
    "base_segments":   {"label": "Base segments", "min": 500, "max": 60000, "step": 100, "default": 8000,
                        "help": "Bezier segments in the base scribble."},
    "base_min_step":   {"label": "Base min step px", "min": 2, "max": 50, "step": 1, "default": 6},
    "base_max_step":   {"label": "Base max step px", "min": 5, "max": 200, "step": 1, "default": 36},
    "base_candidates": {"label": "Base direction samples", "min": 6, "max": 64, "step": 1, "default": 20},
    "base_dark_exp":   {"label": "Base dark bias", "min": 0.5, "max": 6.0, "step": 0.1, "default": 1.8},
    "base_edge_w":     {"label": "Base edge weight", "min": 0.0, "max": 4.0, "step": 0.05, "default": 0.9},
    "base_smooth":     {"label": "Base smoothness", "min": 0.0, "max": 0.95, "step": 0.05, "default": 0.7},
    "base_ctrl":       {"label": "Base control factor", "min": 0.1, "max": 2.0, "step": 0.05, "default": 0.6},
    "base_stroke":     {"label": "Base stroke width", "min": 0.1, "max": 2.0, "step": 0.1, "default": 0.45},

    "detail_segments": {"label": "Detail strokes", "min": 200, "max": 80000, "step": 100, "default": 12000},
    "detail_step":     {"label": "Detail stroke length px", "min": 2, "max": 40, "step": 1, "default": 10},
    "detail_candidates":{"label": "Detail direction samples", "min": 6, "max": 64, "step": 1, "default": 16},
    "edge_weight":     {"label": "Detail edge weight", "min": 0.0, "max": 6.0, "step": 0.05, "default": 1.6},
    "edge_sharp":      {"label": "Edge sharpness", "min": 0.5, "max": 4.0, "step": 0.1, "default": 1.8},
    "detail_face_only":{"label": "Detail face only 0 or 1", "min": 0, "max": 1, "step": 1, "default": 1},
    "detail_stroke":   {"label": "Detail stroke width", "min": 0.1, "max": 2.0, "step": 0.1, "default": 0.35},

    "seed":            {"label": "Random seed", "min": 0, "max": 999999, "step": 1, "default": 0}
}

def _bilinear(arr, x, y):
    h, w = arr.shape
    if x < 0 or y < 0 or x >= w - 1 or y >= h - 1:
        xi = int(min(max(x, 0), w - 1)); yi = int(min(max(y, 0), h - 1))
        return arr[yi, xi]
    x0 = int(math.floor(x)); y0 = int(math.floor(y))
    x1 = x0 + 1; y1 = y0 + 1
    fx = x - x0; fy = y - y0
    v00 = arr[y0, x0]; v10 = arr[y0, x1]
    v01 = arr[y1, x0]; v11 = arr[y1, x1]
    return (v00 * (1 - fx) * (1 - fy) + v10 * fx * (1 - fy) + v01 * (1 - fx) * fy + v11 * fx * fy)

def _face_mask(gray_u8):
    h, w = gray_u8.shape[:2]
    try:
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = cascade.detectMultiScale(gray_u8, scaleFactor=1.1, minNeighbors=5,
                                         minSize=(int(w*0.08), int(h*0.08)))
    except Exception:
        faces = []
    if len(faces) == 0:
        return np.ones_like(gray_u8, dtype=np.float32)
    x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])
    mask = np.zeros_like(gray_u8, dtype=np.float32)
    cx, cy = x + fw * 0.5, y + fh * 0.5
    rx, ry = fw * 0.55, fh * 0.7
    Y, X = np.ogrid[:h, :w]
    m = ((X - cx) / max(rx, 1e-6))**2 + ((Y - cy) / max(ry, 1e-6))**2
    mask = (m <= 1.0).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (0, 0), fw * 0.08)
    return mask

def generate(input_path, output_path, params, progress=None):
    def p(pct, msg=""):
        if progress: progress(pct, msg)

    b_segments = int(params["base_segments"])
    b_min = float(params["base_min_step"]); b_max = float(params["base_max_step"])
    b_K = int(params["base_candidates"])
    b_dark = float(params["base_dark_exp"])
    b_edge_w = float(params["base_edge_w"])
    b_smooth = float(params["base_smooth"])
    b_ctrl = float(params["base_ctrl"])
    b_stroke = float(params["base_stroke"])

    d_segments = int(params["detail_segments"])
    d_len = float(params["detail_step"])
    d_K = int(params["detail_candidates"])
    e_w = float(params["edge_weight"])
    e_sharp = float(params["edge_sharp"])
    face_only = int(params["detail_face_only"]) == 1
    d_stroke = float(params["detail_stroke"])

    seed = int(params["seed"])
    if seed > 0: random.seed(seed)

    im = Image.open(input_path).convert("L")
    w, h = im.size
    gray_u8 = np.asarray(im, dtype=np.uint8)
    gray = gray_u8.astype(np.float32) / 255.0
    dmap = 1.0 - gray

    gx = cv2.Scharr(gray_u8, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(gray_u8, cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx * gx + gy * gy)
    if np.max(mag) > 0: mag = mag / (np.max(mag) + 1e-6)
    grad_ang = np.arctan2(gy + 1e-12, gx + 1e-12)
    tan_ang = grad_ang + math.pi * 0.5

    face_mask = _face_mask(gray_u8)
    if not face_only:
        face_mask = np.ones_like(face_mask, dtype=np.float32)

    # Pass 1
    p(0, "Base scribble")
    flat = dmap.flatten()
    weights = np.power(np.maximum(flat, 1e-6), max(0.001, b_dark))
    if np.sum(weights) <= 0: weights = np.ones_like(weights)
    start_idx = random.choices(range(weights.size), weights=weights, k=1)[0]
    y0 = start_idx // w; x0 = start_idx % w
    x = float(x0) + 0.5; y = float(y0) + 0.5
    ta = _bilinear(tan_ang, x, y)
    if np.isnan(ta): ta = random.uniform(0, 2 * math.pi)
    prev_dir = np.array([math.cos(ta), math.sin(ta)], dtype=np.float32)
    base_cmds = [f"M {x:.2f},{y:.2f}"]

    def base_score(cx, cy, dx, dy, step_len):
        px = cx + dx * step_len; py = cy + dy * step_len
        if px < 0 or px >= w: dx = -dx; px = cx + dx * step_len
        if py < 0 or py >= h: dy = -dy; py = cy + dy * step_len
        taps = 4
        s_dark = 0.0; s_edge = 0.0
        for t in range(1, taps + 1):
            tt = t / taps
            qx = cx + dx * step_len * tt
            qy = cy + dy * step_len * tt
            s_dark += _bilinear(dmap, qx, qy)
            s_edge += _bilinear(mag, qx, qy)
        s_dark /= taps
        s_edge = (s_edge ** 1.5)
        base_attr = (s_dark ** b_dark) * (1.0 + b_edge_w * s_edge)
        forward = max(0.0, dx * prev_dir[0] + dy * prev_dir[1])
        return max(1e-6, base_attr * (0.5 + 0.5 * forward)), px, py

    for i in range(b_segments):
        step_len = random.uniform(b_min, b_max)
        weights_dir, cands = [], []
        for k in range(b_K):
            a = 2 * math.pi * k / b_K + random.uniform(-math.pi / b_K, math.pi / b_K)
            dx = math.cos(a); dy = math.sin(a)
            score, px, py = base_score(x, y, dx, dy, step_len)
            cands.append((dx, dy, px, py)); weights_dir.append(score)
        idx = random.choices(range(b_K), weights=weights_dir, k=1)[0]
        dx, dy, nx, ny = cands[idx]
        new_dir = np.array([dx, dy], dtype=np.float32)
        new_dir /= (np.linalg.norm(new_dir) + 1e-8)
        dir_blend = prev_dir * b_smooth + new_dir * (1.0 - b_smooth)
        if np.linalg.norm(dir_blend) < 1e-6: dir_blend = new_dir
        dir_blend /= (np.linalg.norm(dir_blend) + 1e-8)
        c1x = x + prev_dir[0] * step_len * b_ctrl
        c1y = y + prev_dir[1] * step_len * b_ctrl
        c2x = nx - dir_blend[0] * step_len * b_ctrl
        c2y = ny - dir_blend[1] * step_len * b_ctrl
        base_cmds.append(f"C {c1x:.2f},{c1y:.2f} {c2x:.2f},{c2y:.2f} {nx:.2f},{ny:.2f}")
        x, y = nx, ny
        prev_dir = dir_blend
        if i % 200 == 0:
            p( int(50 * (i+1) / max(1, b_segments)), "Base scribble" )

    # Pass 2
    p(50, "Detail strokes")
    detail_cmds = []
    edge_mask = mag * face_mask
    flat_e = edge_mask.flatten()
    if np.max(flat_e) <= 0: flat_e = np.ones_like(flat_e)
    probs = (np.maximum(flat_e, 1e-6) ** e_sharp)
    probs = probs / (np.sum(probs) + 1e-9)

    for i in range(d_segments):
        idx = np.random.choice(len(flat_e), p=probs)
        sy = idx // w; sx = idx % w
        x0 = sx + 0.5; y0 = sy + 0.5
        tan = _bilinear(tan_ang, x0, y0)
        if np.isnan(tan): tan = random.uniform(0, 2 * math.pi)

        best = None
        for k in range(d_K):
            a = tan + random.uniform(-math.pi * 0.25, math.pi * 0.25)
            dx = math.cos(a); dy = math.sin(a)
            px = x0 + dx * d_len; py = y0 + dy * d_len
            if px < 0 or px >= w: dx = -dx; px = x0 + dx * d_len
            if py < 0 or py >= h: dy = -dy; py = y0 + dy * d_len
            taps = 3
            s_edge = 0.0
            for t in range(1, taps + 1):
                tt = t / taps
                qx = x0 + dx * d_len * tt
                qy = y0 + dy * d_len * tt
                s_edge += _bilinear(mag, qx, qy)
            s_edge = (s_edge / taps) ** e_sharp
            s_dark = _bilinear(dmap, px, py)
            score = (1.0 + e_w * s_edge) * (0.5 + 0.5 * s_dark)
            if best is None or score > best[0]:
                best = (score, dx, dy, px, py)
        if best is None: continue
        _, dx, dy, px, py = best
        c1x = x0 + dx * d_len * 0.33
        c1y = y0 + dy * d_len * 0.33
        c2x = x0 + dx * d_len * 0.66
        c2y = y0 + dy * d_len * 0.66
        detail_cmds.append(f"M {x0:.2f},{y0:.2f} C {c1x:.2f},{c1y:.2f} {c2x:.2f},{c2y:.2f} {px:.2f},{py:.2f}")

        if i % 400 == 0:
            # map second half of the bar
            p(50 + int(49 * (i+1) / max(1, d_segments)), "Detail strokes")

    with open(output_path, "w") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">\n')
        f.write(f'  <g id="base" stroke="black" fill="none" stroke-width="{b_stroke}">\n')
        f.write(f'    <path d="{" ".join(base_cmds)}"/>\n')
        f.write(f'  </g>\n')
        f.write(f'  <g id="detail" stroke="black" fill="none" stroke-width="{d_stroke}">\n')
        f.write(f'    <path d="{" ".join(detail_cmds)}"/>\n')
        f.write(f'  </g>\n')
        f.write(f'</svg>\n')
    p(100, "Done")
