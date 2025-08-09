# scribble_cv_app/versions/words_spiral_portrait.py
import math, random
import numpy as np
from PIL import Image

VERSION_INFO = {
    "about": "Single-stroke text spiral. Repeats your text as one continuous path, sizing letters by lightness to form the portrait."
}

PARAMS = {
    "text":         {"label": "Text to draw",      "min": 0,     "max": 0,      "step": 0,    "default": "YOU ARE LOVED ",
                     "help": "This string repeats along the path. Lowercase is converted to uppercase."},
    "min_size":     {"label": "Min letter size",   "min": 2.0,   "max": 20.0,   "step": 0.5,  "default": 4.0,
                     "help": "Smallest letter height in dark areas."},
    "max_size":     {"label": "Max letter size",   "min": 6.0,   "max": 120.0,  "step": 1.0,  "default": 36.0,
                     "help": "Largest letter height in light areas."},
    "size_exp":     {"label": "Size light power",  "min": 0.5,   "max": 3.0,    "step": 0.05, "default": 1.2,
                     "help": "How strongly light pixels enlarge letters."},
    "darkness_exp": {"label": "Darkness bias",     "min": 0.5,   "max": 5.0,    "step": 0.1,  "default": 2.0,
                     "help": "How strongly the spiral is attracted to dark pixels."},
    "spacing":      {"label": "Letter spacing",    "min": 0.6,   "max": 2.0,    "step": 0.05, "default": 1.0,
                     "help": "Scale for advance per letter. Higher spreads letters out."},
    "turns":        {"label": "Spiral turns",      "min": 20,    "max": 400,    "step": 1,    "default": 140,
                     "help": "How many turns the spiral makes across the image."},
    "spiral_tight": {"label": "Spiral tightness",  "min": 0.2,   "max": 5.0,    "step": 0.05, "default": 1.2,
                     "help": "Higher makes tighter coils so the line samples more densely."},
    "jitter":       {"label": "Path jitter",       "min": 0.0,   "max": 2.0,    "step": 0.05, "default": 0.25,
                     "help": "Random wobble added to the spiral direction to avoid banding."},
    "stroke_width": {"label": "Stroke width px",   "min": 0.1,   "max": 2.0,    "step": 0.1,  "default": 0.5,
                     "help": "Final SVG stroke width."},
    "stroke_alpha": {"label": "Stroke opacity",    "min": 0.1,   "max": 1.0,    "step": 0.05, "default": 1.0,
                     "help": "Opacity of the stroke."},
    "seed":         {"label": "Random seed",       "min": 0,     "max": 999999, "step": 1,    "default": 0,
                     "help": "Zero for fresh randomness. Any other number for repeatable output."}
}

# A tiny single-stroke stick font.
# Each glyph is a list of polylines, each polyline is a list of (x, y) in a 1x1 box, baseline at y=0, cap height at y=1.
# We will stitch polylines together without lifting, which preserves single stroke at the cost of small connector lines.
# Advance widths are simple, stored per glyph.
_STICK_FONT = {
    " ": {"adv": 0.5, "strokes": []},
    "A": {"adv": 0.8, "strokes": [[(0.0,0.0),(0.4,1.0),(0.8,0.0)],[(0.2,0.5),(0.6,0.5)]]},
    "B": {"adv": 0.8, "strokes": [[(0.0,0.0),(0.0,1.0),(0.45,1.0),(0.6,0.85),(0.6,0.65),(0.45,0.5),(0.0,0.5),(0.45,0.5),(0.65,0.35),(0.65,0.15),(0.5,0.0),(0.0,0.0)]]},
    "C": {"adv": 0.8, "strokes": [[(0.7,0.85),(0.55,1.0),(0.2,1.0),(0.0,0.8),(0.0,0.2),(0.2,0.0),(0.55,0.0),(0.7,0.15)]]},
    "D": {"adv": 0.85,"strokes": [[(0.0,0.0),(0.0,1.0),(0.45,1.0),(0.75,0.7),(0.75,0.3),(0.45,0.0),(0.0,0.0)]]},
    "E": {"adv": 0.8, "strokes": [[(0.7,1.0),(0.0,1.0),(0.0,0.0),(0.7,0.0)],[(0.0,0.5),(0.5,0.5)]]},
    "F": {"adv": 0.8, "strokes": [[(0.0,0.0),(0.0,1.0),(0.7,1.0)],[(0.0,0.5),(0.5,0.5)]]},
    "G": {"adv": 0.9, "strokes": [[(0.75,0.8),(0.55,1.0),(0.2,1.0),(0.0,0.8),(0.0,0.2),(0.2,0.0),(0.6,0.0),(0.75,0.15),(0.75,0.4),(0.45,0.4)]]},
    "H": {"adv": 0.9, "strokes": [[(0.0,0.0),(0.0,1.0)],[(0.8,0.0),(0.8,1.0)],[(0.0,0.5),(0.8,0.5)]]},
    "I": {"adv": 0.5, "strokes": [[(0.25,0.0),(0.25,1.0)]]},
    "J": {"adv": 0.8, "strokes": [[(0.6,1.0),(0.6,0.2),(0.5,0.0),(0.2,0.0),(0.05,0.2)]]},
    "K": {"adv": 0.85,"strokes": [[(0.0,0.0),(0.0,1.0)],[(0.8,1.0),(0.0,0.5),(0.8,0.0)]]},
    "L": {"adv": 0.8, "strokes": [[(0.0,1.0),(0.0,0.0),(0.7,0.0)]]},
    "M": {"adv": 1.0, "strokes": [[(0.0,0.0),(0.0,1.0),(0.5,0.4),(1.0,1.0),(1.0,0.0)]]},
    "N": {"adv": 0.95,"strokes": [[(0.0,0.0),(0.0,1.0),(0.9,0.0),(0.9,1.0)]]},
    "O": {"adv": 0.9, "strokes": [[(0.2,0.0),(0.0,0.2),(0.0,0.8),(0.2,1.0),(0.7,1.0),(0.9,0.8),(0.9,0.2),(0.7,0.0),(0.2,0.0)]]},
    "P": {"adv": 0.8, "strokes": [[(0.0,0.0),(0.0,1.0),(0.6,1.0),(0.75,0.85),(0.75,0.65),(0.6,0.5),(0.0,0.5)]]},
    "Q": {"adv": 0.95,"strokes": [[(0.2,0.0),(0.0,0.2),(0.0,0.8),(0.2,1.0),(0.7,1.0),(0.9,0.8),(0.9,0.2),(0.7,0.0),(0.2,0.0),(0.7,0.0),(0.95,-0.2)]]},
    "R": {"adv": 0.85,"strokes": [[(0.0,0.0),(0.0,1.0),(0.6,1.0),(0.75,0.85),(0.75,0.65),(0.6,0.5),(0.0,0.5),(0.8,0.0)]]},
    "S": {"adv": 0.8, "strokes": [[(0.7,0.85),(0.55,1.0),(0.2,1.0),(0.05,0.85),(0.05,0.7),(0.2,0.55),(0.55,0.45),(0.7,0.3),(0.7,0.15),(0.55,0.0),(0.2,0.0)]]},
    "T": {"adv": 0.85,"strokes": [[(0.0,1.0),(0.85,1.0)],[(0.425,1.0),(0.425,0.0)]]},
    "U": {"adv": 0.9, "strokes": [[(0.0,1.0),(0.0,0.2),(0.2,0.0),(0.7,0.0),(0.9,0.2),(0.9,1.0)]]},
    "V": {"adv": 0.9, "strokes": [[(0.0,1.0),(0.45,0.0),(0.9,1.0)]]},
    "W": {"adv": 1.2, "strokes": [[(0.0,1.0),(0.3,0.0),(0.6,0.7),(0.9,0.0),(1.2,1.0)]]},
    "X": {"adv": 0.9, "strokes": [[(0.0,1.0),(0.9,0.0)],[(0.9,1.0),(0.0,0.0)]]},
    "Y": {"adv": 0.9, "strokes": [[(0.0,1.0),(0.45,0.55),(0.9,1.0)],[(0.45,0.55),(0.45,0.0)]]},
    "Z": {"adv": 0.85,"strokes": [[(0.0,1.0),(0.85,1.0),(0.0,0.0),(0.85,0.0)]]},
    "0": {"adv": 0.9, "strokes": [[(0.2,0.0),(0.0,0.2),(0.0,0.8),(0.2,1.0),(0.7,1.0),(0.9,0.8),(0.9,0.2),(0.7,0.0),(0.2,0.0)],[(0.9,0.2),(0.0,0.8)]]},
    "1": {"adv": 0.6, "strokes": [[(0.1,0.8),(0.35,1.0),(0.35,0.0)],[(0.0,0.0),(0.6,0.0)]]},
    "2": {"adv": 0.85,"strokes": [[(0.1,0.8),(0.3,1.0),(0.7,1.0),(0.85,0.8),(0.85,0.65),(0.1,0.05),(0.85,0.05)]]},
    "3": {"adv": 0.85,"strokes": [[(0.1,0.8),(0.3,1.0),(0.65,1.0),(0.8,0.85),(0.8,0.7),(0.65,0.55),(0.4,0.55)],[(0.55,0.55),(0.75,0.4),(0.75,0.2),(0.6,0.05),(0.25,0.05),(0.1,0.2)]]},
    "4": {"adv": 0.9, "strokes": [[(0.7,0.0),(0.7,1.0)],[(0.05,0.35),(0.95,0.35)],[(0.05,0.35),(0.7,1.0)]]},
    "5": {"adv": 0.85,"strokes": [[(0.8,1.0),(0.2,1.0),(0.15,0.55),(0.6,0.55),(0.8,0.4),(0.8,0.15),(0.6,0.0),(0.2,0.0)]]},
    "6": {"adv": 0.85,"strokes": [[(0.7,0.85),(0.55,1.0),(0.25,1.0),(0.1,0.8),(0.1,0.2),(0.25,0.0),(0.6,0.0),(0.75,0.15),(0.75,0.35),(0.6,0.5),(0.1,0.5)]]},
    "7": {"adv": 0.85,"strokes": [[(0.0,1.0),(0.85,1.0),(0.2,0.0)]]},
    "8": {"adv": 0.85,"strokes": [[(0.25,0.5),(0.1,0.65),(0.1,0.85),(0.25,1.0),(0.6,1.0),(0.75,0.85),(0.75,0.65),(0.6,0.5),(0.25,0.5),(0.1,0.35),(0.1,0.15),(0.25,0.0),(0.6,0.0),(0.75,0.15),(0.75,0.35),(0.6,0.5)]]},
    "9": {"adv": 0.85,"strokes": [[(0.75,0.65),(0.6,0.5),(0.25,0.5),(0.1,0.65),(0.1,0.85),(0.25,1.0),(0.6,1.0),(0.75,0.85),(0.75,0.15),(0.6,0.0),(0.25,0.0)]]},
    ".": {"adv": 0.35,"strokes": [[(0.15,0.0),(0.2,0.0)]]},
    ",": {"adv": 0.4, "strokes": [[(0.2,0.2),(0.25,0.0), (0.15,-0.15)]]},
    "!": {"adv": 0.4, "strokes": [[(0.2,0.2),(0.2,0.25)],[(0.2,0.35),(0.2,1.0)]]}
}

def _glyph(ch):
    ch = ch.upper()
    if ch in _STICK_FONT:
        return _STICK_FONT[ch]
    return _STICK_FONT[" "]

def _sample_darkness(dmap, x, y):
    h, w = dmap.shape
    xi = min(max(int(x), 0), w - 1)
    yi = min(max(int(y), 0), h - 1)
    return dmap[yi, xi]

def _text_path_points(text, centers, tangents, sizes, spacing):
    # Generate a sequence of absolute points for the continuous text path.
    pts = []
    pen_x, pen_y = centers[0]
    pts.append((pen_x, pen_y))
    text_len = len(text)
    idx = 0
    for i in range(len(centers)):
        ch = text[idx % text_len]
        idx += 1
        g = _glyph(ch)
        adv = g["adv"]
        size = sizes[i]
        cx, cy = centers[i]
        tx, ty = tangents[i]
        # build local axes, x along tangent, y to the left
        ax = tx
        ay = ty
        bx = -ty
        by = tx

        scale = size
        # local start offset to left side bearing
        # anchor each glyph so its baseline sits centered on the path
        # draw strokes
        for stroke in g["strokes"]:
            for j, (lx, ly) in enumerate(stroke):
                gx = cx + (lx - 0.0) * scale * ax + (ly - 0.0) * scale * bx
                gy = cy + (lx - 0.0) * scale * ay + (ly - 0.0) * scale * by
                pts.append((gx, gy))
        # move the imagined pen forward by the advance, scaled and spacing adjusted
        # we do not lift, we just let the next glyph start at the next center
        step = adv * scale * spacing
        # next center position is determined by upstream caller, so nothing here

    return pts

def generate(input_path, output_path, params):
    # read params
    text        = str(params.get("text", "YOU ARE LOVED "))
    rmin        = float(params["min_size"])
    rmax        = float(params["max_size"])
    size_exp    = float(params["size_exp"])
    dark_exp    = float(params["darkness_exp"])
    spacing     = float(params["spacing"])
    turns       = int(params["turns"])
    tight       = float(params["spiral_tight"])
    jitter      = float(params["jitter"])
    stroke_w    = float(params["stroke_width"])
    stroke_a    = float(params["stroke_alpha"])
    seed        = int(params["seed"])

    if seed > 0:
        random.seed(seed)
        np.random.seed(seed)

    # load grayscale, build darkness in 0..1
    img = Image.open(input_path).convert("L")
    w, h = img.size
    gray = np.asarray(img, dtype=np.float32) / 255.0
    dmap = 1.0 - gray  # 0 white, 1 black

    # make a spiral that fills the shorter side
    cx = w * 0.5
    cy = h * 0.5
    max_r = 0.5 * min(w, h) * 0.98
    total_turns = max(1, turns)
    theta_end = 2.0 * math.pi * total_turns
    a = 0.0
    b = max_r / (theta_end ** tight)

    # we will march along theta, choosing step to roughly follow letter advance scale
    # prebuild centers and tangents
    centers = []
    tangents = []
    sizes = []

    theta = 0.001
    last_x = cx
    last_y = cy
    safety = 0
    while theta <= theta_end and safety < 5_000_000:
        safety += 1
        r = a + b * (theta ** tight)
        x = cx + r * math.cos(theta)
        y = cy + r * math.sin(theta)

        # tangent vector
        # derivative for r(theta) * [cos, sin]
        dr_dtheta = b * tight * (theta ** (tight - 1.0)) if theta > 0 else b * tight * 1e-6
        tx = -r * math.sin(theta) + dr_dtheta * math.cos(theta)
        ty =  r * math.cos(theta) + dr_dtheta * math.sin(theta)
        mag = math.hypot(tx, ty) + 1e-9
        tx /= mag
        ty /= mag

        # darkness weighted size
        d = _sample_darkness(dmap, x, y)
        # bias movement to darker zones by nudging the spiral slightly toward the local gradient
        if jitter > 0.0:
            # small random angular jitter
            theta += random.uniform(-0.01, 0.01) * jitter

        # map lightness to size, small in dark, large in light
        light = 1.0 - d
        t = light ** size_exp
        size = rmin + t * (rmax - rmin)

        centers.append((x, y))
        tangents.append((tx, ty))
        sizes.append(size)

        # step forward based on an average glyph width, scaled by spacing and size
        # use a nominal advance of 0.7 em
        nominal_adv = 0.7 * size * spacing
        # convert a distance step into dtheta using current speed along theta
        speed = mag  # ds/dtheta
        dtheta = max(0.002, nominal_adv / (speed + 1e-9))
        # bias step smaller in darker regions so we sample more densely
        dtheta *= 1.0 / (1.0 + d ** dark_exp)
        theta += dtheta

    # build the text path points
    pts = _text_path_points(text if text else " ", centers, tangents, sizes, spacing)

    # stitch into one SVG path, single move at start, then line segments
    if not pts:
        pts = [(0, 0), (w, h)]

    path_cmds = []
    x0, y0 = pts[0]
    path_cmds.append(f"M {x0:.2f},{y0:.2f}")
    for x, y in pts[1:]:
        path_cmds.append(f"L {x:.2f},{y:.2f}")
    path_data = " ".join(path_cmds)

    # write SVG, one path element for speed
    with open(output_path, "w") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">\n')
        f.write(f'  <path d="{path_data}" stroke="black" stroke-opacity="{stroke_a:.3f}" fill="none" stroke-width="{stroke_w}"/>\n')
        f.write('</svg>\n')
