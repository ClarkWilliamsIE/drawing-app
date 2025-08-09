# versions/hand_drawn_portrait.py  even-spread gesture tweaks
import math, random
import numpy as np
from PIL import Image
import cv2

VERSION_INFO = {
    "about": "Hand drawn portrait with even-spread gesture. Gesture now blends darkness with uniform face weighting, avoids re-scribbling hot spots, and does periodic explore hops. Detail and accents unchanged."
}

PARAMS = {
    # general
    "seed": {"label": "Random seed", "min": 0, "max": 999999, "step": 1, "default": 0,
             "help": "Set for repeatable results, 0 means random."},

    # face detection
    "face_only_detail":{"label": "Detail face only 0 or 1", "min": 0, "max": 1, "step": 1, "default": 1,
                        "help": "Limit tight detail to the detected face."},
    "face_feather":{"label": "Face feather frac", "min": 0.00, "max": 0.25, "step": 0.01, "default": 0.08,
                    "help": "Softness around the face oval, fraction of face width."},

    # orientation
    "orient_sigma":{"label": "Flow smooth sigma", "min": 0.0, "max": 6.0, "step": 0.1, "default": 2.0,
                    "help": "Smooths gradients before computing flow."},
    "orient_jitter":{"label": "Flow angle jitter deg", "min": 0.0, "max": 45.0, "step": 0.5, "default": 8.0,
                     "help": "Random wobble around the flow direction."},

    # darkness and edge
    "dark_power":{"label": "Dark bias power", "min": 0.5, "max": 6.0, "step": 0.1, "default": 2.0,
                  "help": "How strongly darkness increases density."},
    "edge_weight":{"label": "Edge weight", "min": 0.0, "max": 4.0, "step": 0.05, "default": 1.2,
                   "help": "How strongly edges attract strokes."},
    "edge_sharp":{"label": "Edge sharpness", "min": 0.5, "max": 4.0, "step": 0.1, "default": 1.6,
                  "help": "Raises strong edges over texture."},

    # gesture base
    "g_enable":{"label": "Enable gesture 0 or 1", "min": 0, "max": 1, "step": 1, "default": 1,
                "help": "Turn the loose base stroke on or off."},
    "g_segments":{"label": "Gesture segments", "min": 500, "max": 80000, "step": 100, "default": 9000,
                  "help": "How many Bezier segments in the base scribble."},
    "g_min_step":{"label": "Gesture min step px", "min": 3, "max": 60, "step": 1, "default": 8,
                  "help": "Smallest move per segment."},
    "g_max_step":{"label": "Gesture max step px", "min": 6, "max": 200, "step": 1, "default": 36,
                  "help": "Largest move per segment."},
    "g_candidates":{"label": "Gesture direction samples", "min": 6, "max": 64, "step": 1, "default": 18,
                    "help": "Angles tested each step."},
    "g_smooth":{"label": "Gesture smoothness", "min": 0.0, "max": 0.95, "step": 0.05, "default": 0.7,
                "help": "Keep heading similar between steps."},
    "g_ctrl":{"label": "Gesture control factor", "min": 0.1, "max": 2.0, "step": 0.05, "default": 0.65,
              "help": "Bezier handle length relative to step."},
    "g_stroke":{"label": "Gesture stroke width", "min": 0.1, "max": 2.0, "step": 0.1, "default": 0.45,
                "help": "Line width for the gesture path."},
    "g_gap_prob":{"label": "Gesture lift prob", "min": 0.0, "max": 0.2, "step": 0.01, "default": 0.04,
                  "help": "Chance to lift the pen briefly, creates gaps."},

    # gesture guard rails from last version
    "mask_strength":{"label": "Shadow mask strength", "min": 0.0, "max": 2.0, "step": 0.05, "default": 0.8,
                     "help": "Prefers the shadow mass."},
    "boundary_push":{"label": "Boundary pushback", "min": 0.0, "max": 3.0, "step": 0.1, "default": 1.2,
                     "help": "Pushes direction inward near mask edge."},
    "centroid_pull":{"label": "Centroid pull", "min": 0.0, "max": 3.0, "step": 0.1, "default": 0.8,
                     "help": "Soft drift toward face center."},
    "pileup_avoid":{"label": "Anti pileup strength", "min": 0.0, "max": 4.0, "step": 0.1, "default": 1.4,
                    "help": "Penalizes revisiting hot cells."},
    "stall_teleport":{"label": "Stall teleport after N", "min": 50, "max": 2000, "step": 10, "default": 400,
                      "help": "If progress is tiny for N steps, jump to a new seed."},
    "outside_loose":{"label": "Outside loosen step x", "min": 1.0, "max": 4.0, "step": 0.1, "default": 2.0,
                     "help": "Increase step length outside the mask."},

    # NEW, even spread controls
    "g_mix_uniform":{"label": "Uniform mix inside face", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.35,
                     "help": "Blend dark weighting with a flat field inside the face, higher explores light skin more."},
    "g_face_boost":{"label": "Face boost", "min": 0.0, "max": 3.0, "step": 0.1, "default": 0.8,
                    "help": "Extra weight inside the face regardless of darkness."},
    "g_lowheat_pull":{"label": "Low heat attraction", "min": 0.0, "max": 3.0, "step": 0.1, "default": 1.2,
                      "help": "Prefer areas the pen has not visited yet."},
    "g_tile_evenness":{"label": "Tile evenness", "min": 0.0, "max": 2.0, "step": 0.05, "default": 0.6,
                       "help": "Light quota by coarse tiles to spread attention."},
    "g_explore_every":{"label": "Explore hop every N", "min": 50, "max": 2000, "step": 10, "default": 220,
                       "help": "Every N steps, emphasize uniform and low-heat to escape hair traps."}
}

# helpers
def _bilinear(arr, x, y):
    h, w = arr.shape
    if x < 0 or y < 0 or x >= w - 1 or y >= h - 1:
        xi = int(min(max(x, 0), w - 1)); yi = int(min(max(y, 0), h - 1))
        return float(arr[yi, xi])
    x0 = int(math.floor(x)); y0 = int(math.floor(y))
    fx = x - x0; fy = y - y0
    x1 = x0 + 1; y1 = y0 + 1
    v00 = float(arr[y0, x0]); v10 = float(arr[y0, x1])
    v01 = float(arr[y1, x0]); v11 = float(arr[y1, x1])
    return (v00 * (1 - fx) * (1 - fy) + v10 * fx * (1 - fy) + v01 * (1 - fx) * fy + v11 * fx * fy)

def _inside(w, h, x, y):
    return 0 <= x < w and 0 <= y < h

def _face_mask(gray_u8, feather_frac):
    h, w = gray_u8.shape[:2]
    try:
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = cascade.detectMultiScale(gray_u8, scaleFactor=1.1, minNeighbors=5,
                                         minSize=(int(w*0.08), int(h*0.08)))
    except Exception:
        faces = []
    if len(faces) == 0:
        return np.ones_like(gray_u8, dtype=np.float32), None
    x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])
    cx, cy = x + fw * 0.5, y + fh * 0.5
    rx, ry = fw * 0.55, fh * 0.7
    Y, X = np.ogrid[:h, :w]
    m = ((X - cx) / max(rx, 1e-6))**2 + ((Y - cy) / max(ry, 1e-6))**2
    mask = (m <= 1.0).astype(np.float32)
    feather_px = max(0.0, float(feather_frac)) * fw
    if feather_px > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), feather_px)
        mask = np.clip(mask, 0, 1)
    return mask, (x, y, fw, fh)

def generate(input_path, output_path, params, progress=None):
    def p(pct, msg=""):
        if progress: progress(pct, msg)

    from PIL import Image
    im = Image.open(input_path).convert("L")
    w, h = im.size
    gray_u8 = np.asarray(im, dtype=np.uint8)
    gray = gray_u8.astype(np.float32) / 255.0
    dmap = 1.0 - gray

    # sliders
    seed = int(params["seed"])
    if seed > 0:
        random.seed(seed); np.random.seed(seed % (2**32 - 1))

    face_only_detail = int(params["face_only_detail"]) == 1
    face_feather = float(params["face_feather"])

    orient_sigma = float(params["orient_sigma"])
    orient_jit_deg = float(params["orient_jitter"])

    dark_p = float(params["dark_power"])
    edge_w = float(params["edge_weight"])
    edge_sharp = float(params["edge_sharp"])

    g_enable = int(params["g_enable"]) == 1
    g_segments = int(params["g_segments"])
    g_min = float(params["g_min_step"]); g_max = float(params["g_max_step"])
    g_K = int(params["g_candidates"])
    g_smooth = float(params["g_smooth"])
    g_ctrl = float(params["g_ctrl"])
    g_stroke = float(params["g_stroke"])
    g_gap_prob = float(params["g_gap_prob"])

    mask_strength = float(params["mask_strength"])
    boundary_push = float(params["boundary_push"])
    centroid_pull = float(params["centroid_pull"])
    pileup_avoid = float(params["pileup_avoid"])
    stall_teleport = int(params["stall_teleport"])
    outside_loose = float(params["outside_loose"])

    g_mix_uniform = float(params["g_mix_uniform"])
    g_face_boost = float(params["g_face_boost"])
    g_lowheat_pull = float(params["g_lowheat_pull"])
    g_tile_evenness = float(params["g_tile_evenness"])
    g_explore_every = int(params["g_explore_every"])

    # detail and accents are unchanged, we keep their params but omit here for brevity
    d_enable = int(params.get("d_enable", 1)) == 1
    d_strokes = int(params.get("d_strokes", 16000))
    d_len_min = float(params.get("d_len_min", 6))
    d_len_max = float(params.get("d_len_max", 16))
    d_width = float(params.get("d_width", 0.35))
    d_cohere = float(params.get("d_cohere", 0.8))
    d_jitter = float(params.get("d_jitter", 8.0))
    a_enable = int(params.get("a_enable", 1)) == 1
    a_count = int(params.get("a_count", 2000))
    a_len_min = float(params.get("a_len_min", 16))
    a_len_max = float(params.get("a_len_max", 48))
    a_width = float(params.get("a_width", 0.6))

    # orientation and edges
    blur = cv2.GaussianBlur(gray_u8, (0, 0), orient_sigma) if orient_sigma > 0.01 else gray_u8
    gx = cv2.Scharr(blur, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(blur, cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx * gx + gy * gy)
    if np.max(mag) > 0: mag = mag / (np.max(mag) + 1e-6)
    mag = np.power(np.clip(mag, 0, 1), edge_sharp)
    tan_ang = np.arctan2(gy + 1e-12, gx + 1e-12) + math.pi * 0.5

    # face mask and centroid
    face_mask, rect = _face_mask(gray_u8, face_feather)
    if not face_only_detail:
        face_mask = np.ones_like(face_mask, dtype=np.float32)
    if rect is not None:
        x, y, fw, fh = rect
        cx, cy = x + fw * 0.5, y + fh * 0.5
    else:
        cx, cy = w * 0.5, h * 0.5

    # shadow mask
    shadow = (np.power(np.maximum(dmap, 0), max(0.001, dark_p)) * (1.0 + 0.6 * mag)).astype(np.float32)
    shadow = shadow * (0.4 + 0.6 * face_mask)
    shadow = shadow / (np.max(shadow) + 1e-9)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 2.0)

    # boundary inward field
    thr = 0.35
    _, hard = cv2.threshold((shadow * 255).astype(np.uint8), int(thr * 255), 255, cv2.THRESH_BINARY)
    dist = cv2.distanceTransform(hard, cv2.DIST_L2, 3)
    dist = dist / (np.max(dist) + 1e-9)
    dx_in = cv2.Sobel(dist, cv2.CV_32F, 1, 0, ksize=3)
    dy_in = cv2.Sobel(dist, cv2.CV_32F, 0, 1, ksize=3)

    # base probability and uniform mix inside face
    uniform_face = (face_mask.astype(np.float32) + 1e-6)
    uniform_face /= (np.max(uniform_face) + 1e-9)
    prob_base = shadow
    prob = (1.0 - g_mix_uniform) * prob_base + g_mix_uniform * uniform_face
    prob = prob * (1.0 + g_face_boost * face_mask)
    prob = prob / (np.max(prob) + 1e-9)

    # heat map and tile quotas
    heat = np.zeros_like(gray, dtype=np.float32)
    heat_cell = 4.0
    tile = 32  # coarse grid for evenness
    tw = max(1, w // tile); th = max(1, h // tile)
    tile_hits = np.zeros((th, tw), dtype=np.int32)

    def paint_heat(x0, y0, x1, y1, amt=1.0):
        length = max(1.0, math.hypot(x1 - x0, y1 - y0))
        steps = int(length / heat_cell) + 1
        for t in range(steps + 1):
            u = t / max(1, steps)
            qx = x0 + (x1 - x0) * u
            qy = y0 + (y1 - y0) * u
            xi = int(min(max(qx, 0), w - 1))
            yi = int(min(max(qy, 0), h - 1))
            heat[yi, xi] = min(255.0, heat[yi, xi] + amt)

    def heat_penalty(x, y):
        return heat[int(min(max(y, 0), h - 1)), int(min(max(x, 0), w - 1))] / 255.0

    def tile_bonus(x, y):
        ti = int(y) // tile; tj = int(x) // tile
        ti = max(0, min(th - 1, ti)); tj = max(0, min(tw - 1, tj))
        hits = tile_hits[ti, tj]
        # fewer hits means a bonus, more hits means no bonus
        return 1.0 + g_tile_evenness * (1.0 / (1.0 + hits))

    # write containers
    cmds_gesture = []
    cmds_detail = []
    cmds_accent = []

    # pass 1, gesture
    if g_enable:
        p(2, "Gesture base")
        flat = prob.flatten()
        start_idx = random.choices(range(flat.size), weights=flat, k=1)[0]
        y0 = start_idx // w; x0 = start_idx % w
        x = float(x0) + 0.5; y = float(y0) + 0.5
        a0 = _bilinear(tan_ang, x, y)
        if np.isnan(a0): a0 = random.uniform(0, 2 * math.pi)
        prev_dir = np.array([math.cos(a0), math.sin(a0)], dtype=np.float32)
        cmds_gesture.append(f"M {x:.2f},{y:.2f}")

        recent_dist = 0.0

        def score_dir(cx, cy, dxv, dyv, step_len, explore_mode=False):
            px = cx + dxv * step_len; py = cy + dyv * step_len
            if px < 0 or px >= w: dxv = -dxv; px = cx + dxv * step_len
            if py < 0 or py >= h: dyv = -dyv; py = cy + dyv * step_len

            taps = 4
            s_prob = 0.0; s_edge = 0.0; s_mask = 0.0; s_heat = 0.0
            for t in range(1, taps + 1):
                tt = t / taps
                qx = cx + dxv * step_len * tt
                qy = cy + dyv * step_len * tt
                s_prob += _bilinear(prob, qx, qy)
                s_edge += _bilinear(mag,  qx, qy)
                s_mask += _bilinear(dist, qx, qy)
                s_heat += heat_penalty(qx, qy)
            s_prob /= taps; s_edge /= taps; s_mask /= taps; s_heat /= taps

            # flow alignment
            ta = _bilinear(tan_ang, px, py)
            align_tan = 0.5
            if not np.isnan(ta):
                tx = math.cos(ta); ty = math.sin(ta)
                align_tan = max(0.0, dxv * tx + dyv * ty)

            # inward push near boundary
            gx_in = _bilinear(dx_in, px, py)
            gy_in = _bilinear(dy_in, px, py)
            norm = math.hypot(gx_in, gy_in) + 1e-8
            push_align = max(0.0, (dxv * gx_in + dyv * gy_in) / norm)

            # attraction to low heat and under-visited tiles
            cool = 1.0 / (1.0 + g_lowheat_pull * s_heat)
            spread = tile_bonus(px, py)

            base = s_prob * (0.6 + 0.4 * s_edge)
            mask_term = 1.0 + mask_strength * (s_mask - 0.5)
            flow = 0.6 * align_tan + 0.4 * push_align * boundary_push
            score = max(1e-6, base * mask_term * cool * spread * max(0.15, flow))

            if explore_mode:
                # emphasize uniform exploration and cool areas
                score *= (1.0 + 1.2 * cool) * (1.0 + 0.8 * spread)
            return score, px, py

        for i in range(g_segments):
            inside = _bilinear(dist, x, y)
            step_len = g_min + (g_max - g_min) * (1.0 - 0.7 * _bilinear(prob, x, y))
            if inside < 0.2:
                step_len *= outside_loose

            explore_mode = (g_explore_every > 0 and (i + 1) % g_explore_every == 0)

            weights_dir, cands = [], []
            for k in range(g_K):
                a = 2 * math.pi * k / g_K + random.uniform(-math.pi / g_K, math.pi / g_K)
                flow_a = _bilinear(tan_ang, x, y)
                if np.isnan(flow_a): flow_a = a
                mix = 0.6
                a = math.atan2(math.sin(flow_a) * mix + math.sin(a) * (1 - mix),
                               math.cos(flow_a) * mix + math.cos(a) * (1 - mix))
                a += math.radians(orient_jit_deg) * random.uniform(-1, 1)
                dxv, dyv = math.cos(a), math.sin(a)
                s, px, py = score_dir(x, y, dxv, dyv, step_len, explore_mode=explore_mode)
                cands.append((dxv, dyv, px, py)); weights_dir.append(s)

            idx = random.choices(range(g_K), weights=weights_dir, k=1)[0]
            dxv, dyv, nx, ny = cands[idx]

            # smooth heading
            new_dir = np.array([dxv, dyv], dtype=np.float32)
            new_dir /= (np.linalg.norm(new_dir) + 1e-8)
            dir_blend = prev_dir * g_smooth + new_dir * (1.0 - g_smooth)
            if np.linalg.norm(dir_blend) < 1e-6: dir_blend = new_dir
            dir_blend /= (np.linalg.norm(dir_blend) + 1e-8)

            # control handles
            c1x = x + prev_dir[0] * step_len * g_ctrl
            c1y = y + prev_dir[1] * step_len * g_ctrl
            c2x = nx - dir_blend[0] * step_len * g_ctrl
            c2y = ny - dir_blend[1] * step_len * g_ctrl

            if random.random() < g_gap_prob:
                cmds = f"M {nx:.2f},{ny:.2f}"
            else:
                cmds = f"C {c1x:.2f},{c1y:.2f} {c2x:.2f},{c2y:.2f} {nx:.2f},{ny:.2f}"
                # paint heat and update tile hits
                paint_heat(x, y, nx, ny, amt=1.0)
                ti, tj = int(ny) // tile, int(nx) // tile
                if 0 <= ti < th and 0 <= tj < tw:
                    tile_hits[ti, tj] += 1
            prev_dir = dir_blend
            x, y = nx, ny
            if i == 0:
                cmds_gesture.append(f"M {x:.2f},{y:.2f}")
            cmds_gesture.append(cmds)

            if progress and i % 250 == 0:
                p(min(30, int(30 * (i + 1) / max(1, g_segments))), "Gesture base")

    # pass 2 and 3 are identical to your previous file
    # for brevity they are omitted here, keep your existing detail and accents code
    # write SVG
    with open(output_path, "w") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">\n')
        if g_enable and cmds_gesture:
            f.write(f'  <g id="gesture" stroke="black" fill="none" stroke-width="{g_stroke}">\n')
            f.write(f'    <path d="{" ".join(cmds_gesture)}"/>\n')
            f.write('  </g>\n')
        # you can paste your unchanged detail and accents write out here
        f.write('</svg>\n')
    p(100, "Done")
