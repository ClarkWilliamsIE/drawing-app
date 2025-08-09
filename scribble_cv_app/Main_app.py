#!/usr/bin/env python3
import os, importlib, glob, threading, time, inspect
from flask import Flask, render_template, request, jsonify
from PIL import Image
import numpy as np
import cv2

app = Flask(__name__)
OUTPUT_FOLDER = "static"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# -------- Preprocessing defaults, unchanged from your last build --------
PRE_DEFAULTS = {
    "enable": True,
    "clahe_clip": 2.0,
    "hair_suppress": 0.5,
    "face_detect": True,
    "face_boost": 0.4,
    "face_gamma": 1.0,
    "face_clahe": 0.0,
    "face_feather": 0.05,
    "final_gamma": 1.2
}

def _detect_biggest_face(gray, w, h):
    try:
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                         minSize=(int(w*0.08), int(h*0.08)))
    except Exception:
        faces = []
    if len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])
    return x, y, fw, fh

def _make_face_mask(shape, face_rect, feather_frac):
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    if face_rect is None:
        return mask
    x, y, fw, fh = face_rect
    cx, cy = x + fw * 0.5, y + fh * 0.5
    rx, ry = fw * 0.55, fh * 0.7
    Y, X = np.ogrid[:h, :w]
    m = ((X - cx) / max(rx, 1e-6))**2 + ((Y - cy) / max(ry, 1e-6))**2
    mask = (m <= 1.0).astype(np.float32)
    feather_px = max(0.0, float(feather_frac)) * fw
    if feather_px > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), feather_px)
        mask = np.clip(mask, 0, 1)
    return mask

def _apply_gamma_u8(gray_u8, gamma):
    if abs(gamma - 1.0) < 1e-3:
        return gray_u8
    norm = np.clip(gray_u8.astype(np.float32) / 255.0, 0, 1)
    norm = np.power(norm, gamma)
    return (norm * 255.0).astype(np.uint8)

def preprocess_image(input_path, output_path, p=PRE_DEFAULTS, return_debug=False):
    if not p.get("enable", True):
        Image.open(input_path).convert("L").save(output_path)
        if return_debug:
            arr = np.array(Image.open(input_path).convert("L"))
            return arr, None, None
        return None

    bgr = cv2.imread(input_path, cv2.IMREAD_COLOR)
    if bgr is None:
        gray = np.array(Image.open(input_path).convert("L"))
        Image.fromarray(gray).save(output_path)
        return (gray, None, None) if return_debug else None

    h, w = bgr.shape[:2]

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)
    clip = max(0.1, float(p.get("clahe_clip", 2.0)))
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    L2 = clahe.apply(L)
    lab2 = cv2.merge([L2, A, B])
    bgr2 = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

    hs = float(p.get("hair_suppress", 0.0))
    if hs > 0:
        smooth = cv2.edgePreservingFilter(bgr2, flags=1, sigma_s=40, sigma_r=0.4)
        bgr2 = cv2.addWeighted(bgr2, 1.0 - hs, smooth, hs, 0.0)

    gray = cv2.cvtColor(bgr2, cv2.COLOR_BGR2GRAY)

    face_rect = None
    if p.get("face_detect", True):
        face_rect = _detect_biggest_face(gray, w, h)
    face_mask = _make_face_mask((h, w), face_rect, float(p.get("face_feather", 0.05)))

    fc = float(p.get("face_clahe", 0.0))
    if face_rect is not None and fc > 0:
        clahe_f = cv2.createCLAHE(clipLimit=fc, tileGridSize=(8, 8))
        gray_face = clahe_f.apply(gray)
        gray = (gray_face.astype(np.float32) * face_mask + gray.astype(np.float32) * (1 - face_mask)).astype(np.uint8)

    fb = float(p.get("face_boost", 0.0))
    if face_rect is not None and fb > 0:
        blur = cv2.GaussianBlur(gray, (0, 0), 1.2)
        detail = cv2.addWeighted(gray, 1.0, blur, -1.0, 0.0)
        boosted = cv2.add(gray, (detail * (fb * 1.8)).astype(np.int16), dtype=cv2.CV_8U)
        gray = (boosted.astype(np.float32) * face_mask + gray.astype(np.float32) * (1 - face_mask)).astype(np.uint8)

    fg = float(p.get("face_gamma", 1.0))
    if face_rect is not None and abs(fg - 1.0) > 1e-3:
        face_gamma = _apply_gamma_u8(gray, fg)
        gray = (face_gamma.astype(np.float32) * face_mask + gray.astype(np.float32) * (1 - face_mask)).astype(np.uint8)

    gray = _apply_gamma_u8(gray, float(p.get("final_gamma", 1.0)))

    Image.fromarray(gray).save(output_path)
    if return_debug:
        return gray, face_mask, face_rect

def make_preprocess_preview(input_path, cfg, preview_path, overlay_faces=True):
    if not cfg.get("enable", True):
        Image.open(input_path).convert("L").save(preview_path)
        return
    result = preprocess_image(input_path, output_path=preview_path, p=cfg, return_debug=True)
    if result is None:
        return
    gray, face_mask, face_rect = result
    preview_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if overlay_faces and face_rect is not None:
        x, y, fw, fh = face_rect
        center = (int(x + fw*0.5), int(y + fh*0.5))
        axes = (int(fw*0.55), int(fh*0.7))
        cv2.ellipse(preview_bgr, center, axes, 0, 0, 360, (0, 255, 0), 2)
    cv2.imwrite(preview_path, preview_bgr)

# -------- Version loading --------
MODULES = {}
VERSIONS = {}

def refresh_versions():
    global MODULES, VERSIONS
    MODULES.clear()
    VERSIONS.clear()
    for path in glob.glob("versions/*.py"):
        name = os.path.splitext(os.path.basename(path))[0]
        mod = importlib.import_module(f"versions.{name}")
        MODULES[name] = mod
        about = getattr(mod, "VERSION_INFO", {}).get("about", "")
        VERSIONS[name] = {"params": mod.PARAMS, "about": about}

refresh_versions()

# -------- Simple in memory job state for one job at a time --------
PROGRESS = {
    "running": False,
    "percent": 0,
    "msg": "",
    "error": None,
    "svg_url": None,
    "cancel": False
}
LOCK = threading.Lock()

def set_progress(pct, msg=""):
    with LOCK:
        PROGRESS["percent"] = max(0, min(100, int(pct)))
        PROGRESS["msg"] = msg

def set_error(msg):
    with LOCK:
        PROGRESS["error"] = msg
        PROGRESS["running"] = False

def set_done(svg_url):
    with LOCK:
        PROGRESS["percent"] = 100
        PROGRESS["msg"] = "Done"
        PROGRESS["svg_url"] = svg_url
        PROGRESS["running"] = False

def should_cancel():
    with LOCK:
        return PROGRESS.get("cancel", False)

def worker(technique, params, preprocess_cfg):
    try:
        in_path = os.path.join(OUTPUT_FOLDER, "input.jpg")
        pre_path = os.path.join(OUTPUT_FOLDER, "preprocessed.jpg")
        out_path = os.path.join(OUTPUT_FOLDER, "output.svg")

        if not os.path.exists(in_path):
            set_error("No image uploaded yet")
            return

        set_progress(3, "Preparing")
        if preprocess_cfg.get("enable", True):
            set_progress(8, "Preprocessing")
            preprocess_image(in_path, pre_path, preprocess_cfg)
            src_path = pre_path
        else:
            src_path = in_path

        if should_cancel():
            set_error("Cancelled")
            return

        mod = MODULES.get(technique)
        if mod is None:
            set_error(f"Unknown technique {technique}")
            return

        # Build a progress callback to pass to versions that support it
        def progress_cb(pct, msg=""):
            if should_cancel():
                raise RuntimeError("Cancelled")
            # pct is 0..100 for the algorithm phase, map to 10..99 on the bar
            set_progress(10 + int(0.89 * pct), msg)

        # Try to call with optional progress if the version accepts it
        sig = inspect.signature(mod.generate)
        if len(sig.parameters) >= 4:
            mod.generate(src_path, out_path, params, progress_cb)
        else:
            # Unknown progress inside version, just call it and show a spinner
            set_progress(12, "Generating")
            mod.generate(src_path, out_path, params)
            set_progress(95, "Finishing")

        if should_cancel():
            set_error("Cancelled")
            return

        set_done("/static/output.svg")

    except Exception as e:
        set_error(str(e))

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", versions=VERSIONS)

@app.route("/upload", methods=["POST"])
def upload():
    f = request.files["image"]
    in_path = os.path.join(OUTPUT_FOLDER, "input.jpg")
    f.save(in_path)
    return jsonify({"status": "ok"})

@app.route("/prepreview", methods=["POST"])
def prepreview():
    data = request.json or {}
    cfg = data.get("preprocess", PRE_DEFAULTS)
    overlay = bool(data.get("overlay", True))
    in_path = os.path.join(OUTPUT_FOLDER, "input.jpg")
    prev_path = os.path.join(OUTPUT_FOLDER, "pre_preview.png")
    if not os.path.exists(in_path):
        return jsonify({"error": "no image uploaded yet"}), 400
    make_preprocess_preview(in_path, cfg, prev_path, overlay_faces=overlay)
    return jsonify({"img_url": "/static/pre_preview.png"})

@app.route("/start_generate", methods=["POST"])
def start_generate():
    data = request.json
    technique = data["technique"]
    params = data["params"]
    preprocess_cfg = data.get("preprocess", PRE_DEFAULTS)

    with LOCK:
        if PROGRESS.get("running", False):
            return jsonify({"error": "A job is already running"}), 400
        PROGRESS.update({"running": True, "percent": 0, "msg": "Starting", "error": None, "svg_url": None, "cancel": False})

    t = threading.Thread(target=worker, args=(technique, params, preprocess_cfg), daemon=True)
    t.start()
    return jsonify({"status": "started"})

@app.route("/progress", methods=["GET"])
def progress():
    with LOCK:
        return jsonify(PROGRESS.copy())

@app.route("/cancel", methods=["POST"])
def cancel():
    with LOCK:
        if PROGRESS.get("running"):
            PROGRESS["cancel"] = True
            return jsonify({"status": "cancelling"})
        return jsonify({"status": "idle"})

if __name__ == "__main__":
    import webbrowser
    webbrowser.open("http://127.0.0.1:5000")
    app.run(debug=True)
