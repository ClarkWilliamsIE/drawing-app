# versions/crosshatch_two_angle_dark.py
import math, random
import numpy as np
from PIL import Image
import cv2  # only for optional blur

VERSION_INFO = {
    "about": "Two angle cross hatch focused on dark areas, density and stroke length scale with darkness. Simple and fast."
}

PARAMS = {
    # angles
    "angle_deg":      {"label": "Base angle deg",      "min": -90, "max": 90,  "step": 1,   "default": 0,
                       "help": "First hatch family angle in degrees. The second family is 90 degrees from this."},

    # spacing and length
    "pitch_min":      {"label": "Min spacing px",      "min": 2,   "max": 40,  "step": 1,   "default": 6,
                       "help": "Closest spacing between strokes in very dark regions."},
    "pitch_max":      {"label": "Max spacing px",      "min": 5,   "max": 80,  "step": 1,   "default": 26,
                       "help": "Widest spacing in bright regions."},
    "len_min":        {"label": "Min stroke len px",   "min": 2,   "max": 40,  "step": 1,   "default": 6,
                       "help": "Shortest micro stroke length in bright regions."},
    "len_max":        {"label": "Max stroke len px",   "min": 4,   "max": 120, "step": 1,   "default": 24,
                       "help": "Longest micro stroke length in dark regions."},

    # darkness control
    "darkness_exp":   {"label": "Darkness power",      "min": 0.5, "max": 6.0, "step": 0.1, "default": 1.8,
                       "help": "Raises darkness before mapping to spacing and length, higher means stronger response."},
    "dark_cutoff":    {"label": "Draw only if dark >", "min": 0.0, "max": 1.0, "step": 0.02,"default": 0.15,
                       "help": "Skip strokes where darkness is below this threshold. Darkness 0 is white, 1 is black."},
    "blur_sigma":     {"label": "Darkness blur sigma", "min": 0.0, "max": 3.0, "step": 0.1, "default": 0.8,
                       "help": "Smooths the darkness map so spacing changes more gracefully."},

    # look and jitter
    "stroke_width":   {"label": "Stroke width px",     "min": 0.1, "max": 2.0, "step": 0.1, "default": 0.35,
                       "help": "SVG line width for hatch strokes."},
    "jitter_pos":     {"label": "Position jitter px",  "min": 0.0, "max": 3.0, "step": 0.1, "default": 0.6,
                       "help": "Small random offset for midpoints, helps avoid a grid feel."},
    "jitter_ctrl":    {"label": "Control jitter px",   "min": 0.0, "max": 6.0, "step": 0.2, "default": 2.0,
                       "help": "Sideways wobble on Bezier handles, adds hand vibe."},

    # misc
    "seed":           {"label": "Random seed",         "min": 0,   "max": 999999, "step": 1, "default": 0,
                       "help": "Set for repeatable results, 0 means random."}
}

def _inside(w, h, x, y):
    return 0 <= x < w and 0 <= y < h

def _bilinear(arr, x, y):
    h, w = arr.shape
    if x < 0 or y < 0 or x >= w - 1 or y >= h - 1:
        xi = int(min(max(x, 0), w - 1)); yi = int(min(max(y, 0), h - 1))
        return float(arr[yi, xi])
    x0 = int(x); y0 = int(y)
    fx = x - x0; fy = y - y0
    v00 = float(arr[y0, x0]); v10 = float(arr[y0, x0+1])
    v01 = float(arr[y0+1, x0]); v11 = float(arr[y0+1, x0+1])
    return (v00 * (1 - fx) * (1 - fy) + v10 * fx * (1 - fy) + v01 * (1 - fx) * fy + v11 * fx * fy)

def generate(input_path, output_path, params, progress=None):
    def p(pct, msg=""):
        if progress: progress(pct, msg)

    # read sliders
    ang0_deg   = float(params["angle_deg"])
    pitch_min  = float(params["pitch_min"])
    pitch_max  = float(params["pitch_max"])
    len_min    = float(params["len_min"])
    len_max    = float(params["len_max"])
    dark_p     = float(params["darkness_exp"])
    dark_cut   = float(params["dark_cutoff"])
    blur_sigma = float(params["blur_sigma"])
    stroke_w   = float(params["stroke_width"])
    jit_pos    = float(params["jitter_pos"])
    jit_ctrl   = float(params["jitter_ctrl"])
    seed       = int(params["seed"])

    if seed > 0:
        random.seed(seed); np.random.seed(seed % (2**32 - 1))

    # load image to darkness
    im = Image.open(input_path).convert("L")
    w, h = im.size
    gray = np.asarray(im, dtype=np.float32) / 255.0
    dark = 1.0 - gray
    if blur_sigma > 0.01:
        k = max(3, int(round(blur_sigma * 6)) | 1)
        dark = cv2.GaussianBlur(dark, (k, k), blur_sigma)
    # power map, keeps highlights cleaner, deepens shadows
    darkp = np.power(np.clip(dark, 0, 1), max(0.001, dark_p))

    # build two angles, 90 degrees apart
    angles = [math.radians(ang0_deg), math.radians(ang0_deg + 90.0)]

    # output buckets
    groups = []

    # for progress estimate, rough line count per family based on max spacing across short side
    diag = math.hypot(w, h)
    half_margin = diag * 0.1
    est_lines = int((w + h) / max(1.0, pitch_max)) * len(angles)
    done_lines = 0

    for ai, ang in enumerate(angles):
        ux, uy = math.cos(ang), math.sin(ang)       # along line
        nx, ny = -uy, ux                             # normal, for parallel offsets

        # span of offsets that cover the image
        corners = [(0,0),(w,0),(0,h),(w,h)]
        projs = [cx * nx + cy * ny for (cx, cy) in corners]
        min_off, max_off = min(projs) - half_margin, max(projs) + half_margin

        cmds = []
        off = min_off
        line_index = 0
        base_pitch = pitch_max

        while off <= max_off:
            # line anchor
            cx = w * 0.5 + nx * off
            cy = h * 0.5 + ny * off

            # walk along the line
            span = diag + 2 * half_margin
            step_sample = 2.0  # sampling increment for measuring local darkness
            t = -span * 0.5
            dist_since = 0.0

            while t <= span * 0.5:
                x = cx + ux * t
                y = cy + uy * t
                if _inside(w, h, x, y):
                    d = _bilinear(darkp, x, y)  # 0 to 1
                    if d >= dark_cut:
                        # local spacing, smaller where darker
                        pitch_local = pitch_max - d * (pitch_max - pitch_min)
                        if dist_since >= pitch_local:
                            # micro stroke around this midpoint
                            L = len_min + d * (len_max - len_min)
                            half = 0.5 * L
                            # small pos jitter so it does not look griddy
                            jx = random.uniform(-jit_pos, jit_pos)
                            jy = random.uniform(-jit_pos, jit_pos)
                            mx = x + jx
                            my = y + jy

                            x0 = mx - ux * half
                            y0 = my - uy * half
                            x3 = mx + ux * half
                            y3 = my + uy * half

                            # Bezier handles with sideways wobble
                            c1x = mx - ux * half * 0.33 + nx * random.uniform(-jit_ctrl, jit_ctrl)
                            c1y = my - uy * half * 0.33 + ny * random.uniform(-jit_ctrl, jit_ctrl)
                            c2x = mx + ux * half * 0.33 + nx * random.uniform(-jit_ctrl, jit_ctrl)
                            c2y = my + uy * half * 0.33 + ny * random.uniform(-jit_ctrl, jit_ctrl)

                            # keep inside by simple shrink if needed
                            if not (_inside(w, h, x0, y0) and _inside(w, h, x3, y3)):
                                tries = 0
                                while tries < 6 and not (_inside(w, h, x0, y0) and _inside(w, h, x3, y3)):
                                    half *= 0.85
                                    x0 = mx - ux * half; y0 = my - uy * half
                                    x3 = mx + ux * half; y3 = my + uy * half
                                    tries += 1
                                if tries >= 6 and not (_inside(w, h, x0, y0) and _inside(w, h, x3, y3)):
                                    # give up on this stroke
                                    pass
                                else:
                                    cmds.append(f"M {x0:.2f},{y0:.2f} C {c1x:.2f},{c1y:.2f} {c2x:.2f},{c2y:.2f} {x3:.2f},{y3:.2f}")
                            else:
                                cmds.append(f"M {x0:.2f},{y0:.2f} C {c1x:.2f},{c1y:.2f} {c2x:.2f},{c2y:.2f} {x3:.2f},{y3:.2f}")

                            dist_since = 0.0
                    dist_since += step_sample

                t += step_sample

            off += base_pitch
            line_index += 1
            done_lines += 1
            if progress and est_lines > 0 and line_index % 8 == 0:
                pct = min(99, int(100.0 * done_lines / max(1, est_lines)))
                p(pct, f"Hatching family {ai + 1} of 2")

        groups.append(cmds)

    # write SVG
    with open(output_path, "w") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">\n')
        for i, cmds in enumerate(groups):
            f.write(f'  <g id="hatch_{i+1}" stroke="black" fill="none" stroke-width="{stroke_w}">\n')
            if cmds:
                f.write(f'    <path d="{" ".join(cmds)}"/>\n')
            f.write('  </g>\n')
        f.write('</svg>\n')
    p(100, "Done")
