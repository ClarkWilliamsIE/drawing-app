# scribble_cv_app/versions/words_spiral_hersheyfy.py
import math, random
import numpy as np
from PIL import Image, ImageDraw, ImageFont

VERSION_INFO = {
    "about": "Single stroke text spiral. Approximates a Hershey style centerline from any TTF by skeletonizing each glyph."
}

PARAMS = {
    "text":         {"label": "Text to draw",      "min": 0,     "max": 0,      "step": 0,    "default": "YOU ARE LOVED ",
                     "help": "String repeats along the spiral."},
    "font_path":    {"label": "Font path TTF",     "min": 0,     "max": 0,      "step": 0,    "default": "DejaVuSans.ttf",
                     "help": "Path to a TTF or OTF on your system."},
    "font_px":      {"label": "Glyph render px",   "min": 32,    "max": 512,    "step": 8,    "default": 160,
                     "help": "Raster size used for skeleton. Larger can be cleaner, slower too."},
    "charset":      {"label": "Chars to build",    "min": 0,     "max": 0,      "step": 0,    "default": "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?:;()[]{}+-=/'\"& ",
                     "help": "Glyphs to prebuild. Others become space."},
    "min_size":     {"label": "Min letter size",   "min": 2.0,   "max": 20.0,   "step": 0.5,  "default": 4.0,
                     "help": "Smallest letter height in dark areas."},
    "max_size":     {"label": "Max letter size",   "min": 6.0,   "max": 120.0,  "step": 1.0,  "default": 36.0,
                     "help": "Largest letter height in light areas."},
    "size_exp":     {"label": "Size light power",  "min": 0.5,   "max": 3.0,    "step": 0.05, "default": 1.2,
                     "help": "How strongly light pixels enlarge letters."},
    "darkness_exp": {"label": "Darkness bias",     "min": 0.5,   "max": 5.0,    "step": 0.1,  "default": 2.0,
                     "help": "How strongly the spiral packs into dark pixels."},
    "spacing":      {"label": "Letter spacing",    "min": 0.6,   "max": 2.0,    "step": 0.05, "default": 1.0,
                     "help": "Scale for advance per letter."},
    "turns":        {"label": "Spiral turns",      "min": 20,    "max": 400,    "step": 1,    "default": 140,
                     "help": "How many turns the spiral makes."},
    "spiral_tight": {"label": "Spiral tightness",  "min": 0.2,   "max": 5.0,    "step": 0.05, "default": 1.2,
                     "help": "Higher makes tighter coils."},
    "jitter":       {"label": "Path jitter",       "min": 0.0,   "max": 2.0,    "step": 0.05, "default": 0.2,
                     "help": "Small random wobble to reduce banding."},
    "stroke_width": {"label": "Stroke width px",   "min": 0.1,   "max": 2.0,    "step": 0.1,  "default": 0.5,
                     "help": "SVG stroke width."},
    "stroke_alpha": {"label": "Stroke opacity",    "min": 0.1,   "max": 1.0,    "step": 0.05, "default": 1.0,
                     "help": "Opacity of the stroke."},
    "seed":         {"label": "Random seed",       "min": 0,     "max": 999999, "step": 1,    "default": 0,
                     "help": "Zero for fresh randomness, else repeatable output."}
}

# cache for built glyphs
_GLYPHS = None

def _safe_font_metrics(font, px):
    """Return ascent and descent with broad Pillow compatibility."""
    try:
        ascent, descent = font.getmetrics()
        if ascent is None or descent is None:
            raise AttributeError
        return int(ascent), int(descent)
    except Exception:
        # Fallback, measure a capital H box height as ascent
        w = px * 2
        h = px * 2
        img = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(img)
        # draw near top left
        draw.text((0, 0), "H", 255, font=font)
        bbox = img.getbbox()
        if bbox:
            ascent = max(1, bbox[3] - bbox[1])
        else:
            ascent = px
        descent = int(0.25 * ascent)
        return int(ascent), int(descent)

def _text_advance(draw, font, ch):
    """Measure advance width with fallbacks across Pillow versions."""
    # Preferred
    try:
        return float(font.getlength(ch))
    except Exception:
        pass
    # Older but available on ImageDraw
    try:
        return float(draw.textlength(ch, font=font))
    except Exception:
        pass
    # Oldest fallback, approximate with getsize
    try:
        w, _ = font.getsize(ch)
        return float(w)
    except Exception:
        return 0.0

def _render_glyph_mask(font, ascent, px, ch):
    """Render a glyph to a binary mask, return mask and advance width."""
    W = px * 2
    H = px * 2
    img = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(img)

    # Place glyph so baseline is near 3 quarters down, no anchor usage for compatibility
    baseline = int(H * 0.75)
    y = baseline - ascent
    draw.text((0, y), ch, 255, font=font)

    bbox = img.getbbox()
    if not bbox:
        return None, 0.0

    cropped = img.crop(bbox)
    # Advance width
    adv = _text_advance(draw, font, ch)

    arr = (np.array(cropped) > 128).astype(np.uint8)
    return arr, float(adv)

def _build_glyphs(font_path, px, charset):
    # Load font
    try:
        font = ImageFont.truetype(font_path, px)
    except Exception:
        font = ImageFont.load_default()

    ascent, descent = _safe_font_metrics(font, px)
    cap_h = max(1, ascent)

    glyphs = {}
    # Preallocate a draw object for width fallback if needed
    tmp_img = Image.new("L", (px * 2, px * 2), 0)
    tmp_draw = ImageDraw.Draw(tmp_img)

    for ch in charset:
        if ch == "\n":
            continue
        mask, adv = _render_glyph_mask(font, ascent, px, ch)
        if mask is None or adv <= 0:
            glyphs[ch] = {"adv": 0.5, "strokes": []}
            continue
        skel = _skeletonize(mask)
        strokes = _trace_skeleton(skel)

        # Convert pixel coords to unit cap height, baseline at y 0
        scaled = []
        for poly in strokes:
            if len(poly) < 2:
                continue
            pts = [((x) / cap_h, (ascent - y) / cap_h) for x, y in poly]
            scaled.append(pts)

        adv_units = max(0.2, adv / cap_h)
        glyphs[ch] = {"adv": adv_units, "strokes": scaled}

    # Always include space
    if " " not in glyphs:
        glyphs[" "] = {"adv": 0.5, "strokes": []}

    return glyphs

def _skeletonize(binary):
    """Zhang Suen style thinning on a 0,1 array."""
    img = binary.copy().astype(np.uint8)
    h, w = img.shape

    def neighbors(y, x):
        p2 = img[y-1, x]     if y > 0            else 0
        p3 = img[y-1, x+1]   if y > 0 and x+1<w  else 0
        p4 = img[y, x+1]     if x+1<w            else 0
        p5 = img[y+1, x+1]   if y+1<h and x+1<w  else 0
        p6 = img[y+1, x]     if y+1<h            else 0
        p7 = img[y+1, x-1]   if y+1<h and x>0    else 0
        p8 = img[y, x-1]     if x>0              else 0
        p9 = img[y-1, x-1]   if y>0 and x>0      else 0
        return [p2,p3,p4,p5,p6,p7,p8,p9]

    def transitions(ns):
        s = 0
        for i in range(8):
            if ns[i] == 0 and ns[(i+1) % 8] == 1:
                s += 1
        return s

    changed = True
    while changed:
        changed = False
        remove = []
        for y in range(1, h-1):
            for x in range(1, w-1):
                if img[y, x] == 1:
                    ns = neighbors(y, x)
                    B = sum(ns)
                    A = transitions(ns)
                    if 2 <= B <= 6 and A == 1 and ns[0]*ns[2]*ns[4] == 0 and ns[2]*ns[4]*ns[6] == 0:
                        remove.append((y, x))
        if remove:
            for y, x in remove:
                img[y, x] = 0
            changed = True

        remove = []
        for y in range(1, h-1):
            for x in range(1, w-1):
                if img[y, x] == 1:
                    ns = neighbors(y, x)
                    B = sum(ns)
                    A = transitions(ns)
                    if 2 <= B <= 6 and A == 1 and ns[0]*ns[2]*ns[6] == 0 and ns[0]*ns[4]*ns[6] == 0:
                        remove.append((y, x))
        if remove:
            for y, x in remove:
                img[y, x] = 0
            changed = True
    return img

def _trace_skeleton(skel):
    """Trace 8 connected skeleton pixels into polylines."""
    h, w = skel.shape
    visited = np.zeros_like(skel, dtype=np.uint8)
    dirs = [(-1, 0),(-1, 1),(0, 1),(1, 1),(1, 0),(1,-1),(0,-1),(-1,-1)]

    def nbrs_all(y, x):
        out = []
        for dy, dx in dirs:
            ny, nx = y+dy, x+dx
            if 0 <= ny < h and 0 <= nx < w and skel[ny, nx]:
                out.append((ny, nx))
        return out

    def nbrs_unvisited(y, x):
        out = []
        for dy, dx in dirs:
            ny, nx = y+dy, x+dx
            if 0 <= ny < h and 0 <= nx < w and skel[ny, nx] and not visited[ny, nx]:
                out.append((ny, nx))
        return out

    points = np.argwhere(skel == 1)
    if points.size == 0:
        return []

    # Degree map
    deg = np.zeros((h, w), dtype=np.uint8)
    for y, x in points:
        deg[y, x] = len(nbrs_all(y, x))

    seeds = [(y, x) for y, x in points if deg[y, x] <= 1]
    if not seeds:
        seeds = [tuple(points[0])]

    polylines = []
    for sy, sx in seeds:
        if visited[sy, sx]:
            continue
        poly = [(sx, sy)]
        visited[sy, sx] = 1
        cy, cx = sy, sx
        prev = None
        while True:
            nbrs = nbrs_unvisited(cy, cx)
            if not nbrs:
                break
            # choose neighbor that keeps direction if possible
            if prev is not None:
                pdy, pdx = cy - prev[0], cx - prev[1]
                best = min(nbrs, key=lambda q: (q[0]-cy - pdy)**2 + (q[1]-cx - pdx)**2)
            else:
                best = nbrs[0]
            poly.append((best[1], best[0]))
            visited[best] = 1
            prev = (cy, cx)
            cy, cx = best
        if len(poly) >= 2:
            polylines.append(poly)

    # Sweep any remaining
    for y, x in np.argwhere((skel == 1) & (visited == 0)):
        poly = [(x, y)]
        visited[y, x] = 1
        cy, cx = y, x
        while True:
            nbrs = nbrs_unvisited(cy, cx)
            if not nbrs:
                break
            nxt = nbrs[0]
            poly.append((nxt[1], nxt[0]))
            visited[nxt] = 1
            cy, cx = nxt
        if len(poly) >= 2:
            polylines.append(poly)

    return polylines

def _sample_darkness(dmap, x, y):
    h, w = dmap.shape
    xi = min(max(int(x), 0), w - 1)
    yi = min(max(int(y), 0), h - 1)
    return dmap[yi, xi]

def _text_path_points(text, glyphs, centers, tangents, sizes):
    pts = []
    idx = 0
    n = max(1, len(text))
    for i in range(len(centers)):
        ch = text[idx % n]
        idx += 1
        g = glyphs.get(ch, glyphs.get(ch.upper(), glyphs[" "]))
        cx, cy = centers[i]
        tx, ty = tangents[i]
        ax, ay = tx, ty
        bx, by = -ty, tx
        scale = sizes[i]
        for stroke in g["strokes"]:
            for lx, ly in stroke:
                gx = cx + lx * scale * ax + ly * scale * bx
                gy = cy + lx * scale * ay + ly * scale * by
                pts.append((gx, gy))
    return pts

def generate(input_path, output_path, params):
    # read params
    text        = str(params.get("text", "YOU ARE LOVED "))
    font_path   = str(params.get("font_path", "DejaVuSans.ttf"))
    font_px     = int(params.get("font_px", 160))
    charset     = str(params.get("charset", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?:;()[]{}+-=/'\"& "))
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

    # load grayscale
    img = Image.open(input_path).convert("L")
    w, h = img.size
    gray = np.asarray(img, dtype=np.float32) / 255.0
    dmap = 1.0 - gray

    # build glyphs once
    global _GLYPHS
    if _GLYPHS is None:
        _GLYPHS = _build_glyphs(font_path, font_px, charset)

    # spiral centers
    cx0 = w * 0.5
    cy0 = h * 0.5
    max_r = 0.5 * min(w, h) * 0.98
    total_turns = max(1, turns)
    theta_end = 2.0 * math.pi * total_turns
    a = 0.0
    b = max_r / (theta_end ** tight)

    centers = []
    tangents = []
    sizes = []

    theta = 0.001
    safety = 0
    while theta <= theta_end and safety < 4_000_000:
        safety += 1
        r = a + b * (theta ** tight)
        x = cx0 + r * math.cos(theta)
        y = cy0 + r * math.sin(theta)

        # tangent vector
        dr_dtheta = b * tight * (theta ** (tight - 1.0)) if theta > 0 else b * tight * 1e-6
        tx = -r * math.sin(theta) + dr_dtheta * math.cos(theta)
        ty =  r * math.cos(theta) + dr_dtheta * math.sin(theta)
        mag = math.hypot(tx, ty) + 1e-9
        tx /= mag
        ty /= mag

        if jitter > 0.0:
            theta += random.uniform(-0.01, 0.01) * jitter

        # map lightness to size, small in dark, large in light
        d = _sample_darkness(dmap, x, y)
        light = 1.0 - d
        t = light ** size_exp
        size = rmin + t * (rmax - rmin)

        centers.append((x, y))
        tangents.append((tx, ty))
        sizes.append(size)

        # step forward based on an average glyph width, scaled by spacing and size
        nominal_adv = 0.7 * size * spacing
        speed = mag
        dtheta = max(0.002, nominal_adv / (speed + 1e-9))
        dtheta *= 1.0 / (1.0 + d ** dark_exp)
        theta += dtheta

    pts = _text_path_points(text if text else " ", _GLYPHS, centers, tangents, sizes)

    if not pts:
        pts = [(0, 0), (w, h)]

    # one continuous path
    cmds = []
    x0, y0 = pts[0]
    cmds.append(f"M {x0:.2f},{y0:.2f}")
    for x, y in pts[1:]:
        cmds.append(f"L {x:.2f},{y:.2f}")
    path_data = " ".join(cmds)

    with open(output_path, "w") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">\n')
        f.write(f'  <path d="{path_data}" stroke="black" stroke-opacity="{stroke_a:.3f}" fill="none" stroke-width="{stroke_w}"/>\n')
        f.write('</svg>\n')
