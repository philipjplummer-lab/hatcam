#!/usr/bin/env python3
"""
hat_cam.py - put hats on anyone who walks in front of the Elegoo car camera.

Usage:
    python hat_cam.py                      # Elegoo ESP32-CAM stream (default URL)
    python hat_cam.py --source 0           # laptop webcam, for testing at your desk
    python hat_cam.py --source http://192.168.4.1:81/stream
    python hat_cam.py --hat cowboy         # start with a given hat
    python hat_cam.py --theme christmas    # Christmas set (auto-on in December)
    python hat_cam.py --hat santa          # start with a Christmas hat
    python hat_cam.py --fullscreen         # start fullscreen
    python hat_cam.py --headless           # no window; saves frames to ./hat_frames/

Window controls:
    click a hat in the toolbar, or press 1-9 to pick a hat, h = next hat
    t or the first toolbar button = switch everyday hats <-> Christmas set
    n = snow on/off (Christmas set)
    f or double-click = fullscreen on the current monitor (Esc leaves it)
    drag the window edges to resize; the video keeps its shape
    d = show raw detections (for tuning), s = save a snapshot, q or Esc = quit

Hats stay on when people turn their heads: turned faces are still followed,
and if the face disappears (looking away) the hat follows the head's
appearance for up to --turn-hold seconds.

Hats: party, cowboy, crown (princess), tophat, wizard, goggles, cow horns,
cat ears, and "mix" (a different one per person). Drop your own transparent PNGs into ./hats/ and they appear
in the toolbar too (the bottom edge of the PNG sits on the forehead).

Christmas set: reindeer (antlers, ears and a glowing Rudolph nose), santa
(hat and beard), santa hat, beard, elf hat, star (a Christmas star on a
headband) and mix, with falling snow. PNGs in ./hats/christmas/ join this set.
The nose and beard sit on the face, so like the goggles they hide while a
head is turned away.

Face detection uses OpenCV's YuNet neural network (models/*.onnx, downloaded
automatically when missing and the laptop has internet). If it is not
available it falls back to the older Haar detector, which makes more mistakes.

Needs only OpenCV (opencv-python, or the distro python3-opencv) and numpy.
"""
import argparse
import glob
import math
import os
import threading
import time
import urllib.request

import cv2
import numpy as np

DEFAULT_URL = "http://192.168.4.1:81/stream"
HERE = os.path.dirname(os.path.abspath(__file__))
PARTY_COLORS = [(60, 60, 230), (230, 160, 40), (60, 200, 60), (200, 60, 200)]  # BGR

# YuNet: the 2023 model needs OpenCV >= 4.8; older OpenCV needs the 2022 model.
_ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
YUNET_MODELS = {
    "new": ("face_detection_yunet_2023mar.onnx",
            _ZOO + "main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"),
    "old": ("face_detection_yunet_2022mar.onnx",
            _ZOO + "c97242ce7f2a554e288b50eabd9f5df957e78801/"
                   "models/face_detection_yunet/face_detection_yunet_2022mar.onnx"),
}


def parse_args():
    p = argparse.ArgumentParser(description="Hats on faces from the Elegoo camera")
    p.add_argument("--source", default=DEFAULT_URL,
                   help="stream URL, video file, or webcam index like 0")
    p.add_argument("--hat", default=None,
                   help="starting hat: party, cowboy, crown, tophat, wizard, goggles, "
                        "horns, catears, reindeer, santa, santahat, beard, elf, star, "
                        "mix, or the name of a PNG in ./hats/ (default: first of the theme)")
    p.add_argument("--theme", choices=["auto", "everyday", "christmas"], default="auto",
                   help="hat set to start with (auto = Christmas from Dec 1 to Jan 6)")
    p.add_argument("--no-snow", action="store_true",
                   help="no falling snow with the Christmas set (toggle with n)")
    p.add_argument("--headless", action="store_true",
                   help="no display window; write frames to --outdir instead")
    p.add_argument("--outdir", default="hat_frames", help="folder for saved frames")
    p.add_argument("--save-every", type=float, default=1.0,
                   help="headless mode: seconds between saved frames")
    p.add_argument("--width", type=int, default=640,
                   help="shrink the displayed video to at most this width")
    p.add_argument("--det-width", type=int, default=640,
                   help="width of the image the detector sees; small camera frames are "
                        "enlarged (up to 2x) to reach it. Bigger = finds smaller/farther "
                        "faces (640 finds faces ~14 px wide), smaller = less CPU")
    p.add_argument("--detector", choices=["auto", "yunet", "haar"], default="auto",
                   help="face detector (auto = YuNet if available, else Haar)")
    p.add_argument("--min-score", type=float, default=0.75,
                   help="YuNet confidence 0-1; raise it if you still get false faces")
    p.add_argument("--confirm", type=int, default=0,
                   help="frames a face must be seen before it gets a hat "
                        "(default 2 for YuNet, 3 for Haar)")
    p.add_argument("--turn-hold", type=float, default=2.0,
                   help="seconds a hat follows a head after its face turns out of view")
    p.add_argument("--fullscreen", action="store_true",
                   help="start fullscreen (press f to toggle)")
    p.add_argument("--debug", action="store_true",
                   help="start with raw detection boxes shown (toggle with d)")
    p.add_argument("--bodies", action="store_true",
                   help="also detect whole people (slower), for when faces are turned away")
    return p.parse_args()


# --------------------------------------------------------------------------
# Detection. Every detector returns "heads": dicts with the midpoint between
# the eyes (cx, cy), the eye distance d (sets the hat size), the head roll
# angle in radians, the face box (for debug drawing) and the source kind.
# --------------------------------------------------------------------------

def find_haar_model(name="haarcascade_frontalface_alt2.xml"):
    """Locate a Haar model: pip OpenCV, distro (dnf/EPEL) OpenCV, or this folder."""
    dirs = []
    data = getattr(cv2, "data", None)
    if data is not None and hasattr(data, "haarcascades"):
        dirs.append(data.haarcascades)
    dirs += [HERE, os.path.join(HERE, "models"),
             "/usr/share/opencv4/haarcascades", "/usr/share/OpenCV/haarcascades",
             "/usr/share/opencv/haarcascades", "/usr/local/share/opencv4/haarcascades"]
    for d in dirs:
        path = os.path.join(d, name)
        if os.path.isfile(path):
            return path
    return None


def cv_version():
    return tuple(int(v) for v in cv2.__version__.split(".")[:2])


def find_yunet_models(download=True):
    """YuNet model files to try, best first. The model that suits this OpenCV is
    downloaded if it's missing, even when an older one is already on disk: the
    2022 model does not load on new OpenCV (5.x)."""
    if not hasattr(cv2, "FaceDetectorYN"):
        return []
    keys = ["new", "old"] if cv_version() >= (4, 8) else ["old"]
    models_dir = os.path.join(HERE, "models")
    name, url = YUNET_MODELS[keys[0]]
    path = os.path.join(models_dir, name)
    if download and not os.path.isfile(path):
        print(f"Downloading face model {name} ...")
        try:
            os.makedirs(models_dir, exist_ok=True)
            with urllib.request.urlopen(url, timeout=10) as r:
                data = r.read()
            if len(data) < 100_000:
                raise ValueError("download too small")
            with open(path, "wb") as f:
                f.write(data)
        except Exception as e:  # no internet (e.g. on the car's Wi-Fi)
            print(f"  could not download ({e}).")
    return [p for p in (os.path.join(models_dir, YUNET_MODELS[k][0]) for k in keys)
            if os.path.isfile(p)]


class YuNetDetector:
    name = "YuNet"

    def __init__(self, path, min_score):
        # Run with a low threshold; faces below min_score are "weak": they can keep
        # an existing hat moving (turned heads score lower) but never start a new one.
        self.min_score = min_score
        self.net = cv2.FaceDetectorYN.create(path, "", (320, 240), min(0.45, min_score),
                                             0.3, 50)
        self.size = None

    def detect(self, img):
        h, w = img.shape[:2]
        if self.size != (w, h):
            self.net.setInputSize((w, h))
            self.size = (w, h)
        _, faces = self.net.detect(img)
        heads = []
        if faces is None:
            return heads
        for f in faces:
            x, y, bw, bh = (float(v) for v in f[:4])
            if bw < 8 or not (0.5 < bw / bh < 1.5):  # odd shapes aren't faces
                continue
            e1, e2 = np.array(f[4:6], float), np.array(f[6:8], float)
            if e1[0] > e2[0]:
                e1, e2 = e2, e1
            nose = np.array(f[8:10], float)
            eye_d = float(np.hypot(*(e2 - e1)))
            if eye_d > 0.75 * bw:
                continue
            # When the head turns, the eyes look closer together: size the hat from
            # the face height instead so it doesn't shrink.
            d = max(eye_d, 0.25 * bh)
            frontal = min(1.0, eye_d / d)
            # The eye line is unreliable in profile; trust its tilt less
            ang = math.atan2(e2[1] - e1[1], e2[0] - e1[0]) * frontal ** 2
            mid = (e1 + e2) / 2
            # Nose ahead of the eyes = head turned; the skull is behind, so the
            # hat moves back the other way.
            side = np.array([math.cos(ang), math.sin(ang)])
            off = float(np.dot(nose - mid, side))
            c = mid + side * float(np.clip(-1.6 * off, -1.2 * d, 1.2 * d))
            heads.append(dict(cx=c[0], cy=c[1], d=d, ang=ang, box=(x, y, bw, bh),
                              kind="face", strong=float(f[14]) >= self.min_score,
                              eox=(mid[0] - c[0]) / d, eoy=(mid[1] - c[1]) / d,
                              nox=(nose[0] - c[0]) / d, noy=(nose[1] - c[1]) / d,
                              frontal=frontal))
        return heads


class HaarDetector:
    name = "Haar"

    def __init__(self, path):
        self.model = cv2.CascadeClassifier(path)
        if self.model.empty():
            raise RuntimeError("could not load " + path)

    def detect(self, img):
        gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        min_face = max(18, img.shape[1] // 28)
        faces = self.model.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6,
                                            minSize=(min_face, min_face))
        return [dict(cx=x + w / 2, cy=y + 0.40 * h, d=0.29 * w, ang=0.0,
                     box=(x, y, w, h), kind="face", strong=True,
                     eox=0.0, eoy=0.0, nox=0.0, noy=0.76, frontal=1.0)
                for (x, y, w, h) in faces]


class BodyDetector:
    """HOG people detector, for people facing away. Guesses where the head is."""

    def __init__(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, img):
        rects, weights = self.hog.detectMultiScale(img, winStride=(8, 8), padding=(8, 8),
                                                   scale=1.05)
        if len(rects) == 0:
            return []
        rects = [tuple(int(v) for v in r) for r in rects]
        weights = [float(w) for w in np.array(weights).ravel()]
        keep = cv2.dnn.NMSBoxes(rects, weights, 0.5, 0.4)
        heads = []
        for i in np.array(keep).ravel():
            px, py, pw, ph = rects[i]
            # In the 64x128 HOG window a person fills roughly y = 10%..90%:
            # the head top is ~10% down and the head is ~11% of the box tall.
            head_h = 0.11 * ph
            heads.append(dict(cx=px + pw / 2, cy=py + 0.10 * ph + 0.55 * head_h,
                              d=0.75 * head_h / 2.4, ang=0.0,
                              box=(px, py, pw, ph), kind="body", strong=True,
                              eox=0.0, eoy=0.0, nox=0.0, noy=0.7, frontal=0.0))
        return heads


def make_face_detector(args):
    if args.detector in ("auto", "yunet"):
        for path in find_yunet_models():
            try:
                det = YuNetDetector(path, args.min_score)
                det.detect(np.zeros((240, 320, 3), np.uint8))  # fail early, not mid-run
                return det
            except cv2.error as e:
                print(f"YuNet model {os.path.basename(path)} failed to load: {e}")
        if args.detector == "yunet":
            raise SystemExit("YuNet is not available; try --detector haar")
        if not hasattr(cv2, "CascadeClassifier"):  # OpenCV 5 has no Haar detector
            raise SystemExit("No face model works with this OpenCV. Put "
                             f"{YUNET_MODELS['new'][0]} in models/ (or run once with "
                             "internet to download it).")
        print("Falling back to the Haar face detector (more false detections). "
              "Run once with internet to fetch the YuNet model into models/.")
    path = find_haar_model() or find_haar_model("haarcascade_frontalface_default.xml")
    if not path:
        raise SystemExit(
            "Could not find a Haar face model.\n"
            f"This cv2 is from: {getattr(cv2, '__file__', '?')}\n"
            "Fix: activate your venv and run 'pip install opencv-python', or put\n"
            "haarcascade_frontalface_alt2.xml next to this script.")
    return HaarDetector(path)


def merge_body_heads(faces, bodies):
    """Drop body-based head guesses for people whose face was already found."""
    out = list(faces)
    for b in bodies:
        px, py, pw, ph = b["box"]
        if any(px <= f["cx"] <= px + pw and py <= f["cy"] <= py + ph * 0.5 for f in faces):
            continue
        out.append(b)
    return out


# --------------------------------------------------------------------------
# Threads: one keeps grabbing the newest camera frame (so the stream buffer
# never piles up = no growing delay), one runs detection on the newest frame.
# The main loop shows every frame and moves hats with the latest detections.
# --------------------------------------------------------------------------

def open_source(src):
    """Open a webcam index, file or network stream."""
    if isinstance(src, str) and src.isdigit():
        src = int(src)
    cap = cv2.VideoCapture(src)
    if isinstance(src, str) and src.startswith(("http", "rtsp")):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class FrameGrabber(threading.Thread):
    def __init__(self, source):
        super().__init__(daemon=True)
        self.source = source
        self.is_file = os.path.isfile(source)
        self.cap = open_source(source)
        if not self.cap.isOpened():
            raise SystemExit(f"Could not open {source}. Is your laptop on the car's "
                             "ELEGOO Wi-Fi, and does the URL load in a browser?")
        fps = self.cap.get(cv2.CAP_PROP_FPS) if self.is_file else 0
        self.period = 1.0 / fps if 0 < fps < 120 else (1 / 25 if self.is_file else 0)
        self.cond = threading.Condition()
        self.frame, self.seq, self.running = None, 0, True

    def run(self):
        fails, t_next = 0, time.time()
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                if self.is_file:  # loop video files, handy for testing
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self.cap.read()
                if not ok:
                    fails += 1
                    if fails > 30:
                        print("Stream lost, reconnecting...")
                        self.cap.release()
                        time.sleep(1)
                        self.cap = open_source(self.source)
                        fails = 0
                    else:
                        time.sleep(0.01)
                    continue
            fails = 0
            with self.cond:
                self.frame = frame
                self.seq += 1
                self.cond.notify_all()
            if self.period:  # play files at their real speed
                t_next = max(t_next + self.period, time.time() - 0.5)
                time.sleep(max(0.0, t_next - time.time()))

    def wait_newer(self, seq, timeout=1.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > seq or not self.running, timeout)
            return self.frame, self.seq

    def stop(self):
        self.running = False
        with self.cond:
            self.cond.notify_all()


class DetectorThread(threading.Thread):
    def __init__(self, grabber, face_det, body_det, det_width):
        super().__init__(daemon=True)
        self.grabber, self.face_det, self.body_det = grabber, face_det, body_det
        self.det_width = det_width
        self.lock = threading.Lock()
        self.result, self.result_id, self.fps, self.running = None, 0, 0.0, True

    def run(self):
        seq = 0
        while self.running:
            frame, seq = self.grabber.wait_newer(seq, timeout=0.5)
            if frame is None:
                continue
            t0 = time.time()
            # Shrink big frames for speed; enlarge small ones so small/far faces
            # are still big enough for the detector to see.
            scale = min(2.0, self.det_width / frame.shape[1])
            if abs(scale - 1) < 0.05:
                scale, small = 1.0, frame
            else:
                small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=(
                    cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR))
            heads = self.face_det.detect(small)
            if self.body_det is not None:
                # People need to be >= 128 px tall for HOG, so give it more pixels
                bscale = min(1.0, max(self.det_width, 480) / frame.shape[1])
                bimg = cv2.resize(frame, None, fx=bscale, fy=bscale,
                                  interpolation=cv2.INTER_AREA) if bscale < 1 else frame
                bodies = self.body_det.detect(bimg)
                for b in bodies:
                    k = scale / bscale
                    b.update(cx=b["cx"] * k, cy=b["cy"] * k, d=b["d"] * k,
                             box=tuple(v * k for v in b["box"]))
                heads = merge_body_heads(heads, bodies)
            for hd in heads:  # back to full-frame pixels
                hd.update(cx=hd["cx"] / scale, cy=hd["cy"] / scale, d=hd["d"] / scale,
                          box=tuple(v / scale for v in hd["box"]))
            dt = time.time() - t0
            with self.lock:
                self.result = heads
                self.result_id += 1
                self.fps = 0.8 * self.fps + 0.2 / max(dt, 1e-3)

    def poll(self, last_id):
        with self.lock:
            return self.result_id, self.result


# --------------------------------------------------------------------------
# Tracking: keeps a hat on each person across frames, hides one-frame
# flukes (must be seen `confirm` times) and follows fast moves without lag.
# --------------------------------------------------------------------------

class Tracker:
    def __init__(self, confirm=2, hold=0.4, turn_hold=2.0):
        self.tracks = []
        self.confirm, self.hold, self.turn_hold = confirm, hold, turn_hold
        self.next_id = 0

    @staticmethod
    def predict(t, now, limit=0.25):
        """Where the head should be now, given how it was moving (fills detector gaps)."""
        dt = min(now - t["seen"], limit)
        return t["cx"] + t["vx"] * dt, t["cy"] + t["vy"] * dt

    @staticmethod
    def grab_template(gray, t):
        """Remember what the top of the head looks like. Hair above the forehead
        looks about the same from the front, side and back, so it survives a turn."""
        d = t["d"]
        x0, x1 = int(max(0, t["cx"] - 1.3 * d)), int(min(gray.shape[1], t["cx"] + 1.3 * d))
        y0, y1 = int(max(0, t["cy"] - 2.2 * d)), int(min(gray.shape[0], t["cy"] - 0.7 * d))
        tpl = gray[y0:y1, x0:x1]
        # Tiny or featureless patches match almost anything: don't follow those
        if x1 - x0 < 24 or y1 - y0 < 13 or tpl.std() < 14:
            t["tpl"] = None
            return
        t["tpl"] = tpl.copy()
        t["tpl_off"] = (t["cx"] - x0, t["cy"] - y0)

    def follow_template(self, gray, t, now):
        """Face not found (turned away?): look for the remembered head nearby."""
        tpl = t.get("tpl")
        if tpl is None:
            return False
        px, py = self.predict(t, now)
        (ox, oy), (th, tw), d = t["tpl_off"], tpl.shape, t["d"]
        # How far it may stray from where its motion says it should be: a head
        # keeps moving the way it was, it doesn't suddenly dart off with someone else
        m = 0.35 * d
        sx0, sy0 = int(max(0, px - ox - m)), int(max(0, py - oy - m))
        sx1 = int(min(gray.shape[1], px - ox + tw + m))
        sy1 = int(min(gray.shape[0], py - oy + th + m))
        if sx1 - sx0 < tw or sy1 - sy0 < th:
            return False
        res = cv2.matchTemplate(gray[sy0:sy1, sx0:sx1], tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score < 0.6:
            return False
        nx, ny = sx0 + loc[0] + ox, sy0 + loc[1] + oy
        for o in self.tracks:  # don't jump onto someone else's face
            if o is not t and o["seen"] == now and o.get("via") == "face":
                bx, by, bw, bh = o["box"]
                if bx <= nx <= bx + bw and by <= ny <= by + bh:
                    return False
        dt = max(now - t["seen"], 1e-3)
        t["vx"] = 0.5 * t["vx"] + 0.5 * (nx - t["cx"]) / dt
        t["vy"] = 0.5 * t["vy"] + 0.5 * (ny - t["cy"]) / dt
        t["cx"], t["cy"], t["seen"], t["via"] = nx, ny, now, "template"
        t["ang"] *= 0.8
        return True  # (template is only refreshed from real detections: no drift)

    def update(self, heads, now, gray=None):
        pairs = []
        for ti, t in enumerate(self.tracks):
            px, py = self.predict(t, now)
            for hi, hd in enumerate(heads):
                dist = math.hypot(hd["cx"] - px, hd["cy"] - py)
                size_ratio = hd["d"] / max(t["d"], 1e-3)
                # Gate ~1.5 head widths: generous so fast movers and a slow
                # detector don't leave a hat behind, but nearest pairs win first.
                gate = 3.5 if hd.get("strong", True) else 2.0  # weak faces: stay close
                if dist < gate * max(t["d"], hd["d"]) and 0.6 < size_ratio < 1.7:
                    pairs.append((dist / max(t["d"], 1e-3), ti, hi))
        pairs.sort()
        used_t, used_h = set(), set()
        for move, ti, hi in pairs:
            if ti in used_t or hi in used_h:
                continue
            used_t.add(ti)
            used_h.add(hi)
            t, hd = self.tracks[ti], heads[hi]
            dt = max(now - t["seen"], 1e-3)
            px, py = self.predict(t, now)
            # Small moves are smoothed (no jitter); big moves snap (no lag)
            a = min(1.0, 0.45 + 0.6 * move)
            nx, ny = px + a * (hd["cx"] - px), py + a * (hd["cy"] - py)
            if dt < 0.5:
                t["vx"] = 0.5 * t["vx"] + 0.5 * (hd["cx"] - t["cx"]) / dt
                t["vy"] = 0.5 * t["vy"] + 0.5 * (hd["cy"] - t["cy"]) / dt
            t["cx"], t["cy"] = nx, ny
            t["d"] += 0.35 * (hd["d"] - t["d"])     # size changes slowly
            t["ang"] += 0.5 * (hd["ang"] - t["ang"])
            for k in ("eox", "eoy", "nox", "noy", "frontal"):
                t[k] += 0.5 * (hd[k] - t[k])
            t["box"], t["kind"], t["via"] = hd["box"], hd["kind"], hd["kind"]
            t["hits"] += 1
            t["seen"] = t["real_seen"] = now
            if gray is not None and hd["kind"] == "face":
                self.grab_template(gray, t)
        for hi, hd in enumerate(heads):
            if hi not in used_h and hd.get("strong", True):  # weak faces can't start hats
                t = dict(hd, id=self.next_id, hits=1, seen=now, real_seen=now,
                         vx=0.0, vy=0.0, via=hd["kind"], tpl=None)
                if gray is not None and hd["kind"] == "face":
                    self.grab_template(gray, t)
                self.tracks.append(t)
                self.next_id += 1
        if gray is not None:
            for t in self.tracks:
                if (t["seen"] != now and t["hits"] >= self.confirm and t["kind"] == "face"
                        and now - t["real_seen"] < self.turn_hold):
                    self.follow_template(gray, t, now)

        def covered(t):  # a lost head now hidden behind someone else's face
            return any(o is not t and o["seen"] == now and o.get("via") != "template"
                       and o["box"][0] <= t["cx"] <= o["box"][0] + o["box"][2]
                       and o["box"][1] <= t["cy"] <= o["box"][1] + o["box"][3]
                       for o in self.tracks)
        # Unconfirmed tracks die as soon as they're missed; confirmed ones get `hold` s
        self.tracks = [t for t in self.tracks
                       if (t["seen"] == now and not (t["via"] == "template" and covered(t)))
                       or (t["hits"] >= self.confirm and now - t["seen"] < self.hold
                           and not covered(t))]

    def visible(self, now):
        out = []
        for t in self.tracks:
            if t["hits"] >= self.confirm:
                cx, cy = self.predict(t, now, limit=0.1)
                out.append(dict(t, cx=cx, cy=cy))
        return out


# --------------------------------------------------------------------------
# Hats are drawn once as transparent sprites, then just scaled/rotated onto
# each head every frame (only the small patch under the hat is touched).
# Sprite units: the wearer's eyes are 100 px apart (head ~240 px wide).
# `anchor` is the sprite point placed at the hat line, `lift` x eye distance
# above it. `mode` says where that line is: "head" = the head (follows turned
# heads too), "eyes" = between the eyes, "face" = the nose tip. Eyes/face
# sprites are only drawn while the face itself is visible.
# A hat is a list of layers, drawn in order (e.g. santa = beard + hat).
# --------------------------------------------------------------------------

class Sprite:
    def __init__(self, w, h, anchor, lift, mode="head"):
        self.bgr = np.zeros((h, w, 3), np.uint8)
        self.a = np.zeros((h, w), np.uint8)
        self.anchor, self.lift, self.mode = anchor, lift, mode

    def poly(self, pts, color):
        pts = [np.array(p, np.int32) for p in pts]
        cv2.fillPoly(self.bgr, pts, color, cv2.LINE_AA)
        cv2.fillPoly(self.a, pts, 255, cv2.LINE_AA)

    def ellipse(self, c, axes, color, start=0, end=360, angle=0):
        c, axes = tuple(int(v) for v in c), tuple(int(v) for v in axes)
        cv2.ellipse(self.bgr, c, axes, angle, start, end, color, -1, cv2.LINE_AA)
        cv2.ellipse(self.a, c, axes, angle, start, end, 255, -1, cv2.LINE_AA)

    def circle(self, c, r, color):
        self.ellipse(c, (r, r), color)

    def line(self, p1, p2, color, th):
        p1, p2 = tuple(int(v) for v in p1), tuple(int(v) for v in p2)
        cv2.line(self.bgr, p1, p2, color, th, cv2.LINE_AA)
        cv2.line(self.a, p1, p2, 255, th, cv2.LINE_AA)

    def outline(self, pts, color, th=3):
        cv2.polylines(self.bgr, [np.array(pts, np.int32)], True, color, th, cv2.LINE_AA)

    def glow(self, mask_fn, color, blur, strength):
        """Soft halo behind what's drawn so far: mask_fn draws the glow shape."""
        m = np.zeros_like(self.a)
        mask_fn(m)
        g = cv2.GaussianBlur(m, (0, 0), blur).astype(np.float32) * strength
        g = np.clip(g, 0, 255).astype(np.uint8)
        under = g > self.a
        self.bgr[under] = color
        self.a[under] = g[under]

    def layer(self):
        return np.dstack([self.bgr, self.a]), self.anchor, self.lift, self.mode


def star_points(c, r_out, r_in, n=5, rot=-90):
    pts = []
    for i in range(2 * n):
        r = r_out if i % 2 == 0 else r_in
        a = math.radians(rot + i * 180 / n)
        pts.append((c[0] + r * math.cos(a), c[1] + r * math.sin(a)))
    return pts


def draw_party(color):
    s = Sprite(260, 330, anchor=(130, 300), lift=1.25)
    base_y, tip = 300, (130, 30)
    cone = [(30, base_y), (230, base_y), tip]
    s.poly([cone], color)
    # Diagonal stripes, clipped to the cone
    stripes = np.zeros_like(s.a)
    for k in range(-300, 300, 50):
        cv2.line(stripes, (30 + k, base_y), (30 + k + 270, base_y - 270), 255, 16, cv2.LINE_AA)
    mask = np.zeros_like(s.a)
    cv2.fillPoly(mask, [np.array(cone, np.int32)], 255, cv2.LINE_AA)
    sel = (stripes > 128) & (mask > 128)
    s.bgr[sel] = (255, 255, 255)
    s.outline(cone, (40, 40, 40), 3)
    s.ellipse((130, base_y), (112, 18), (250, 250, 250))  # fluffy brim
    s.circle(tip, 24, (0, 220, 255))                       # pom-pom
    return s


def draw_cowboy():
    s = Sprite(470, 260, anchor=(235, 215), lift=1.0)
    brown, dark, light = (40, 85, 140), (25, 55, 95), (70, 125, 185)
    band = (30, 30, 40)
    # Brim: a wide ellipse with the ends curled up
    s.ellipse((235, 205), (215, 42), dark)
    s.ellipse((235, 198), (205, 34), brown)
    s.poly([[(20, 170), (75, 200), (40, 215), (14, 195)]], brown)
    s.poly([[(450, 170), (395, 200), (430, 215), (456, 195)]], brown)
    s.ellipse((40, 190), (28, 26), brown, angle=-30)
    s.ellipse((430, 190), (28, 26), brown, angle=30)
    # Crown: tapered with a pinched (dented) top
    crown = [(130, 200), (145, 80), (175, 40), (235, 62), (295, 40), (325, 80), (340, 200)]
    s.poly([crown], brown)
    s.poly([[(175, 40), (235, 62), (295, 40), (285, 75), (235, 92), (185, 75)]], dark)
    s.poly([[(150, 90), (175, 52), (180, 195), (140, 195)]], light)  # highlight
    s.poly([[(136, 160), (334, 160), (338, 192), (132, 192)]], band)
    s.ellipse((235, 205), (215, 42), dark, start=0, end=180)  # front lip of the brim
    s.ellipse((235, 200), (210, 36), brown, start=0, end=180)
    s.poly([[(150, 198), (320, 198), (300, 218), (170, 218)]], (35, 75, 125))
    return s


def draw_crown():
    s = Sprite(280, 220, anchor=(140, 200), lift=1.45)
    gold, gold_dk, gold_lt = (30, 190, 245), (20, 140, 200), (120, 230, 255)
    pts = [(40, 200), (25, 70), (80, 135), (110, 45), (140, 115), (170, 45),
           (200, 135), (255, 70), (240, 200)]
    s.poly([pts], gold)
    s.outline(pts, gold_dk, 4)
    s.poly([[(40, 165), (240, 165), (240, 200), (40, 200)]], gold_dk)
    s.poly([[(44, 170), (236, 170), (236, 196), (44, 196)]], gold)
    for (x, y) in [(25, 70), (110, 45), (170, 45), (255, 70), (140, 115)]:
        s.circle((x, y - 6), 13, (255, 255, 255))
        s.circle((x - 3, y - 9), 5, (255, 255, 255))
    s.circle((140, 108), 14, (200, 90, 255))          # pink heart-ish gem
    for x, col in [(75, (220, 80, 30)), (140, (180, 60, 230)), (205, (60, 200, 60))]:
        s.ellipse((x, 183), (14, 10), col)
        s.circle((x - 4, 180), 3, (255, 255, 255))
    s.line((60, 150), (80, 100), gold_lt, 5)
    return s


def draw_tophat():
    s = Sprite(340, 330, anchor=(170, 300), lift=1.05)
    black, gray = (25, 25, 25), (70, 70, 70)
    s.ellipse((170, 295), (160, 32), black)
    s.poly([[(85, 290), (95, 40), (245, 40), (255, 290)]], black)
    s.ellipse((170, 40), (75, 18), (45, 45, 45))
    s.poly([[(110, 285), (118, 60), (135, 60), (130, 285)]], gray)  # sheen
    s.poly([[(89, 230), (251, 230), (254, 285), (86, 285)]], (40, 40, 200))
    s.ellipse((170, 297), (160, 30), black, start=0, end=180)
    return s


def draw_wizard():
    s = Sprite(400, 420, anchor=(200, 385), lift=1.05)
    blue, dk, gold = (140, 50, 40), (100, 30, 25), (40, 210, 250)
    s.ellipse((200, 385), (190, 34), dk)
    s.poly([[(95, 380), (305, 380), (250, 160), (300, 30), (205, 140)]], blue)
    s.poly([[(220, 160), (300, 30), (250, 170)]], dk)
    s.ellipse((200, 382), (185, 28), blue, start=0, end=180)
    s.poly([[(110, 330), (290, 330), (300, 370), (100, 370)]], gold)
    for c, r in [((170, 260), 22), ((240, 300), 14), ((215, 210), 12), ((140, 340), 9)]:
        s.poly([star_points(c, r, r * 0.45)], (255, 255, 255) if r < 14 else gold)
    return s


def thick_curve(p0, p1, p2, w0, w1, n=24):
    """Polygon for a tapering curved stroke (quadratic Bezier p0->p2 via p1)."""
    p0, p1, p2 = (np.array(p, float) for p in (p0, p1, p2))
    left, right = [], []
    for i in range(n + 1):
        u = i / n
        pt = (1 - u) ** 2 * p0 + 2 * (1 - u) * u * p1 + u ** 2 * p2
        tan = 2 * (1 - u) * (p1 - p0) + 2 * u * (p2 - p1)
        nrm = np.array([-tan[1], tan[0]]) / (np.hypot(*tan) + 1e-9)
        w = (w0 + (w1 - w0) * u) / 2
        left.append(pt + nrm * w)
        right.append(pt - nrm * w)
    return left + right[::-1]


def draw_goggles():
    """Chunky round metal goggles with a black strap, worn over the eyes."""
    s = Sprite(320, 130, anchor=(160, 65), lift=0.0, mode="eyes")
    metal, dark, glass = (200, 200, 205), (110, 110, 118), (120, 95, 70)
    s.poly([[(0, 45), (320, 45), (320, 85), (0, 85)]], (25, 25, 25))   # strap
    s.line((0, 50), (320, 50), (60, 60, 60), 3)
    for cx in (110, 210):
        s.circle((cx, 65), 54, dark)
        s.circle((cx, 65), 49, metal)
        s.circle((cx, 65), 37, dark)
        s.circle((cx, 65), 34, glass)
        for a in range(0, 360, 45):  # rivets
            rx, ry = cx + 43 * math.cos(math.radians(a)), 65 + 43 * math.sin(math.radians(a))
            s.circle((rx, ry), 3, dark)
        cv2.ellipse(s.bgr, (cx - 8, 52), (18, 12), -30, 180, 300, (255, 255, 255), 4,
                    cv2.LINE_AA)
    s.poly([[(150, 58), (170, 58), (170, 72), (150, 72)]], metal)  # bridge
    # See-through lenses: the wearer's real eyes show through tinted glass
    yy, xx = np.mgrid[0:130, 0:320]
    for cx in (110, 210):
        lens = (xx - cx) ** 2 + (yy - 65) ** 2 < 33 ** 2
        hl = s.bgr[:, :, 0] > 250
        s.a[lens & ~hl] = 70
    return s


def draw_horns():
    """Cow horns on a headband, curving up and out."""
    s = Sprite(440, 250, anchor=(220, 190), lift=1.2)
    horn, tip, band = (185, 220, 235), (70, 75, 85), (30, 45, 70)
    cv2.ellipse(s.bgr, (220, 225), (150, 60), 0, 180, 360, band, 12, cv2.LINE_AA)
    cv2.ellipse(s.a, (220, 225), (150, 60), 0, 180, 360, 255, 12, cv2.LINE_AA)
    for sgn in (-1, 1):
        x = lambda v: 220 + sgn * v
        # horn: thick where it meets the band, thin dark tip
        s.poly([thick_curve((x(80), 185), (x(185), 180), (x(190), 40), 44, 8)], horn)
        s.poly([thick_curve((x(188), 90), (x(191), 65), (x(190), 40), 16, 6)], tip)
        s.line((x(95), 165), (x(160), 152), (225, 245, 250), 5)  # shine
        s.ellipse((x(82), 186), (16, 26), band)  # where horn clips onto the band
    return s


def draw_catears():
    """Black cat ears with pink insides on a thin headband."""
    s = Sprite(320, 200, anchor=(160, 185), lift=1.3)
    black, pink = (35, 30, 30), (175, 140, 250)
    cv2.ellipse(s.bgr, (160, 205), (140, 70), 0, 180, 360, black, 10, cv2.LINE_AA)
    cv2.ellipse(s.a, (160, 205), (140, 70), 0, 180, 360, 255, 10, cv2.LINE_AA)
    for sgn in (-1, 1):
        x = lambda v: 160 + sgn * v
        s.poly([[(x(25), 150), (x(125), 165), (x(105), 15)]], black)
        s.poly([[(x(45), 145), (x(110), 153), (x(100), 50)]], pink)
    return s


# ---- Christmas set --------------------------------------------------------

def bezier(p0, p1, p2, n=20):
    """Points along a quadratic Bezier curve p0 -> p2, pulled towards p1."""
    p0, p1, p2 = (np.array(p, float) for p in (p0, p1, p2))
    return [tuple((1 - u) ** 2 * p0 + 2 * (1 - u) * u * p1 + u ** 2 * p2)
            for u in np.linspace(0, 1, n)]


def fluff(s, pts, r, color, shade, seed=1):
    """Fluffy white fur: overlapping puffs along a line of points."""
    rng = np.random.default_rng(seed)
    for (x, y) in pts:
        s.circle((x + rng.uniform(-3, 3), y + rng.uniform(-3, 3) + r * 0.15),
                 r * rng.uniform(0.9, 1.1), shade)
    for (x, y) in pts:
        s.circle((x + rng.uniform(-3, 3), y + rng.uniform(-3, 3)),
                 r * rng.uniform(0.75, 0.95), color)


def draw_santa_hat():
    """Red Santa hat flopping to one side, white fur brim and pom-pom."""
    s = Sprite(410, 350, anchor=(160, 300), lift=1.2)
    red, dark, light = (40, 30, 205), (30, 20, 150), (90, 80, 240)
    white, shade = (248, 248, 250), (205, 205, 215)
    body = (bezier((40, 290), (60, 50), (250, 45)) + bezier((250, 45), (350, 60), (350, 200))
            + bezier((325, 205), (300, 95), (280, 290)))
    s.poly([body], red)
    s.poly([bezier((250, 70), (325, 75), (340, 195)) + bezier((322, 200), (305, 110), (235, 85))],
           dark)  # the fold where it flops over
    s.poly([thick_curve((85, 270), (85, 110), (200, 62), 22, 6)], light)
    fluff(s, [(x, 297) for x in range(48, 280, 16)], 27, white, shade, seed=3)
    fluff(s, [(348 + 14 * math.cos(a), 210 + 14 * math.sin(a))
              for a in np.linspace(0, 2 * math.pi, 7)], 24, white, shade, seed=4)
    return s


def draw_beard():
    """Big curly Santa beard and moustache, worn under the nose. The mouth
    shows through a gap."""
    s = Sprite(300, 300, anchor=(150, 30), lift=0.0, mode="face")
    white, shade, curl = (245, 245, 248), (200, 200, 210), (222, 222, 228)
    outline = [(42, 22), (60, 22), (76, 64), (224, 64), (240, 22), (258, 22), (282, 120),
               (262, 205), (205, 262), (150, 282), (95, 262), (38, 205), (18, 120)]
    s.poly([outline], white)
    edge = []  # curly edge: puffs all round, except the top hidden by the moustache
    for i, (p, q) in enumerate(zip(outline, outline[1:] + outline[:1])):
        if i == 2:
            continue
        n = max(2, int(math.hypot(q[0] - p[0], q[1] - p[1]) / 16))
        edge += [(p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u)
                 for u in np.linspace(0, 1, n, endpoint=False)]
    fluff(s, edge, 16, white, shade, seed=5)
    rng = np.random.default_rng(7)
    for _ in range(40):  # curls
        x, y = rng.uniform(50, 250), rng.uniform(115, 250)
        if cv2.pointPolygonTest(np.array(outline, np.float32), (x, y), True) > 16:
            cv2.ellipse(s.bgr, (int(x), int(y)), (9, 6), rng.uniform(0, 180), 20, 250,
                        curl, 2, cv2.LINE_AA)
    cv2.ellipse(s.a, (150, 100), (30, 13), 0, 0, 360, 0, -1, cv2.LINE_AA)  # mouth gap
    for sgn in (-1, 1):  # moustache: two big curling lobes with a shadow
        x = lambda v: 150 + sgn * v
        lobe = lambda dy: (bezier((x(0), 50 + dy), (x(45), 30 + dy), (x(92), 58 + dy))
                           + bezier((x(92), 58 + dy), (x(118), 68 + dy), (x(112), 40 + dy))
                           + bezier((x(112), 40 + dy), (x(100), 100 + dy), (x(0), 82 + dy)))
        s.poly([lobe(5)], shade)
        s.poly([lobe(0)], white)
        cv2.polylines(s.bgr, [np.array(bezier((x(10), 66), (x(50), 56), (x(90), 70)),
                                       np.int32)], False, curl, 2, cv2.LINE_AA)
    s.line((150, 52), (150, 80), shade, 3)
    return s


def draw_nose():
    """Rudolph's shiny red nose, with a glow."""
    s = Sprite(130, 130, anchor=(65, 65), lift=0.0, mode="face")
    s.glow(lambda m: cv2.circle(m, (65, 65), 34, 255, -1, cv2.LINE_AA), (60, 60, 255), 9, 0.8)
    s.circle((65, 65), 27, (20, 20, 160))
    s.circle((65, 64), 25, (35, 35, 225))
    s.ellipse((56, 54), (10, 7), (200, 200, 255), angle=-30)
    s.circle((53, 52), 3, (255, 255, 255))
    return s


def draw_antlers():
    """Reindeer antlers and furry ears on a headband."""
    s = Sprite(500, 340, anchor=(250, 300), lift=1.3)
    antler, shadow = (110, 160, 205), (70, 110, 150)
    fur, inner, band = (45, 80, 135), (150, 165, 230), (35, 55, 95)
    for sgn in (-1, 1):
        x = lambda v: 250 + sgn * v
        s.ellipse((x(162), 270), (58, 24), fur, angle=-22 * sgn)  # ear
        s.ellipse((x(168), 268), (38, 12), inner, angle=-22 * sgn)
        tines = [((x(70), 268), (x(95), 150), (x(185), 45), 34, 13),
                 ((x(90), 180), (x(52), 130), (x(58), 75), 18, 9),
                 ((x(115), 125), (x(105), 75), (x(130), 32), 16, 8),
                 ((x(150), 85), (x(200), 82), (x(232), 100), 14, 7)]
        for col, off in ((shadow, 4), (antler, 0)):
            for p0, p1, p2, w0, w1 in tines:
                sh = lambda p: (p[0] + off, p[1] + off)
                s.poly([thick_curve(sh(p0), sh(p1), sh(p2), w0, w1)], col)
                s.circle(sh(p2), w1 // 2, col)
    cv2.ellipse(s.bgr, (250, 320), (140, 70), 0, 180, 360, band, 12, cv2.LINE_AA)
    cv2.ellipse(s.a, (250, 320), (140, 70), 0, 180, 360, 255, 12, cv2.LINE_AA)
    return s


def draw_elf():
    """Green elf hat with a curly tip, a jingle bell and a pointed red collar."""
    s = Sprite(380, 420, anchor=(155, 360), lift=1.1)
    green, dark, light = (50, 140, 30), (30, 95, 20), (90, 190, 70)
    red, gold, gold_dk = (40, 35, 200), (30, 200, 250), (20, 140, 200)
    body = (bezier((40, 345), (85, 130), (235, 60)) + bezier((235, 60), (300, 20), (330, 70))
            + bezier((330, 70), (300, 55), (255, 95)) + bezier((255, 95), (250, 220), (270, 345)))
    s.poly([body], green)
    s.poly([bezier((255, 95), (250, 220), (270, 345)) + [(240, 345)]
            + bezier((238, 345), (225, 200), (245, 100))], dark)
    s.poly([thick_curve((80, 320), (95, 170), (200, 85), 20, 5)], light)
    collar = [(30, 330), (280, 330)]
    xs = np.linspace(280, 30, 9)
    for i, x in enumerate(xs):
        collar.append((x, 400 if i % 2 else 362))
    s.poly([collar], red)
    s.outline(collar, (25, 20, 140), 3)
    for i in range(1, 8, 2):  # little white bobbles on the collar points
        s.circle((xs[i], 398), 8, (250, 250, 250))
    s.circle((334, 84), 20, gold_dk)
    s.circle((332, 82), 18, gold)
    s.line((322, 92), (342, 92), gold_dk, 3)
    s.circle((326, 76), 4, (220, 255, 255))
    return s


def draw_star():
    """A glowing golden Christmas star bobbing on a spring above the head."""
    s = Sprite(300, 380, anchor=(150, 340), lift=1.3)
    gold, gold_dk, gold_lt = (30, 200, 255), (10, 140, 220), (150, 245, 255)
    star = star_points((150, 115), 78, 33)
    s.glow(lambda m: cv2.fillPoly(m, [np.array(star_points((150, 115), 95, 50), np.int32)],
                                  255, cv2.LINE_AA), (100, 235, 255), 12, 0.75)
    cv2.ellipse(s.bgr, (150, 380), (135, 70), 0, 180, 360, (40, 35, 190), 12, cv2.LINE_AA)
    cv2.ellipse(s.a, (150, 380), (135, 70), 0, 180, 360, 255, 12, cv2.LINE_AA)
    spring = [(150 + (9 if i % 2 else -9) * (0 < i < 13), 312 - 10 * i) for i in range(14)]
    cv2.polylines(s.bgr, [np.array(spring, np.int32)], False, (200, 200, 205), 5, cv2.LINE_AA)
    cv2.polylines(s.a, [np.array(spring, np.int32)], False, 255, 5, cv2.LINE_AA)
    s.poly([star], gold)
    s.outline(star, gold_dk, 4)
    s.poly([star_points((150, 115), 42, 18)], gold_lt)
    for (x, y), r in (((60, 45), 14), ((245, 60), 11), ((235, 185), 9), ((55, 175), 8)):
        s.poly([star_points((x, y), r, r * 0.3, n=4, rot=0)], (255, 255, 255))
    return s


def draw_tree():
    """Little Christmas tree: the icon for the Christmas set button."""
    s = Sprite(200, 240, anchor=(100, 230), lift=1.0)
    s.poly([[(85, 200), (115, 200), (115, 235), (85, 235)]], (30, 60, 110))
    for y0, half in ((205, 90), (150, 70), (100, 50)):
        s.poly([[(100 - half, y0), (100 + half, y0), (100, y0 - 85)]], (40, 140, 30))
    for (x, y), c in (((70, 185), (40, 40, 220)), ((128, 160), (30, 200, 250)),
                      ((90, 130), (220, 120, 40)), ((115, 95), (40, 40, 220)),
                      ((140, 195), (200, 80, 200))):
        s.circle((x, y), 9, c)
    s.poly([star_points((100, 22), 22, 9)], (30, 200, 255))
    return s


def load_png_hat(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
    ys, xs = np.nonzero(img[:, :, 3] > 20)
    if len(xs) == 0:
        return None
    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]  # trim empty border
    h, w = img.shape[:2]
    k = 270.0 / w  # make it a little wider than the head
    img = cv2.resize(img, (max(1, int(w * k)), max(1, int(h * k))),
                     interpolation=cv2.INTER_AREA)
    s = Sprite(img.shape[1], img.shape[0], anchor=(img.shape[1] / 2, img.shape[0] * 0.92),
               lift=1.15)
    s.bgr, s.a = np.ascontiguousarray(img[:, :, :3]), np.ascontiguousarray(img[:, :, 3])
    return s


def season_theme(today=None):
    """Christmas set from December 1st to January 6th, everyday hats otherwise."""
    t = today or time.localtime()
    return "christmas" if t.tm_mon == 12 or (t.tm_mon == 1 and t.tm_mday <= 6) else "everyday"


class HatBook:
    """All the hat choices, as lists of ready-to-paste BGRA layers, in two sets
    (themes): everyday hats and Christmas. "mix" picks from the current set."""
    THEME_LABELS = {"everyday": "Hats", "christmas": "Xmas"}

    def __init__(self, theme="everyday"):
        self.theme = theme
        L = {("party", i): [draw_party(c).layer()] for i, c in enumerate(PARTY_COLORS)}
        for key, fn in (("cowboy", draw_cowboy), ("crown", draw_crown),
                        ("tophat", draw_tophat), ("wizard", draw_wizard),
                        ("goggles", draw_goggles), ("horns", draw_horns),
                        ("catears", draw_catears), ("elf", draw_elf), ("star", draw_star)):
            L[(key, 0)] = [fn().layer()]
        santa_hat, beard = draw_santa_hat().layer(), draw_beard().layer()
        L[("reindeer", 0)] = [draw_nose().layer(), draw_antlers().layer()]
        L[("santa", 0)] = [beard, santa_hat]
        L[("santahat", 0)] = [santa_hat]
        L[("beard", 0)] = [beard]
        self.layers = L
        self.themed = {
            "everyday": [("party", "Party"), ("cowboy", "Cowboy"), ("crown", "Crown"),
                         ("tophat", "Top hat"), ("wizard", "Wizard"), ("goggles", "Goggles"),
                         ("horns", "Horns"), ("catears", "Cat ears")],
            "christmas": [("reindeer", "Reindeer"), ("santa", "Santa"),
                          ("santahat", "Santa hat"), ("beard", "Beard"), ("elf", "Elf"),
                          ("star", "Star")],
        }
        for theme, folder in (("everyday", "hats"), ("christmas", os.path.join("hats", "christmas"))):
            for path in sorted(glob.glob(os.path.join(HERE, folder, "*.png"))):
                key = os.path.splitext(os.path.basename(path))[0].lower()
                sp = load_png_hat(path)
                if sp is not None and key != "mix" and (key, 0) not in L:
                    L[(key, 0)] = [sp.layer()]
                    self.themed[theme].append((key, key[:9]))
        self.previews = {}
        self.icons = {"everyday": render_preview(L[("party", 0)]),
                      "christmas": render_preview([draw_tree().layer()])}

    @property
    def styles(self):
        return self.themed[self.theme] + [("mix", "Mix")]

    def names(self):
        return [k for k, _ in self.styles]

    def theme_of(self, key):
        for theme, styles in self.themed.items():
            if key in (k for k, _ in styles):
                return theme
        return None

    def get(self, style, track_id):
        if style == "mix":
            real = [k for k, _ in self.themed[self.theme]]
            style = real[track_id % len(real)]
        if style == "party":
            return self.layers[("party", track_id % len(PARTY_COLORS))]
        return self.layers[(style, 0)]

    def preview(self, style):
        if style not in self.previews:
            self.previews[style] = render_preview(self.get(style, 0))
        return self.previews[style]

    def thumbnail(self, style, size, img=None):
        if img is None and style == "mix":  # show two hats side by side
            a, b = (self.preview(k) for k, _ in self.themed[self.theme][:2])
            h = max(a.shape[0], b.shape[0])
            pad = lambda im: np.pad(im, ((h - im.shape[0], 0), (0, 0), (0, 0)))
            img = np.hstack([pad(a), pad(b)])
        elif img is None:
            img = self.preview(style)
        k = min(size[0] / img.shape[1], size[1] / img.shape[0])
        return cv2.resize(img, (max(1, int(img.shape[1] * k)), max(1, int(img.shape[0] * k))),
                          interpolation=cv2.INTER_AREA)


def paste_bgra(dst, src, M):
    """Alpha-blend src (BGRA) into dst (BGR, or BGRA) through the affine map M,
    touching only its patch."""
    h, w = src.shape[:2]
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], float) @ M.T
    x0, y0 = np.floor(corners.min(0)).astype(int)
    x1, y1 = np.ceil(corners.max(0)).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, dst.shape[1]), min(y1, dst.shape[0])
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    M = M.copy()
    M[:, 2] -= (x0, y0)
    patch = cv2.warpAffine(src, M, (x1 - x0, y1 - y0), flags=cv2.INTER_AREA
                           if M[0, 0] ** 2 + M[0, 1] ** 2 < 1 else cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    a = patch[:, :, 3:4].astype(np.float32) * (1 / 255)
    roi = dst[y0:y1, x0:x1]
    if dst.shape[2] == 4:  # "over" onto a transparent canvas (toolbar previews)
        da = roi[:, :, 3:4].astype(np.float32) * (1 / 255)
        oa = a + da * (1 - a)
        rgb = (patch[:, :, :3] * a + roi[:, :, :3] * (da * (1 - a))) / np.maximum(oa, 1e-6)
        roi[:] = np.dstack([rgb, oa * 255]).astype(np.uint8)
        return
    roi[:] = (roi * (1 - a) + patch[:, :, :3] * a).astype(np.uint8)


def draw_hat(frame, track, layers):
    d, ang = track["d"], track["ang"]
    up = np.array([math.sin(ang), -math.cos(ang)])
    k, c, sn = d / 100.0, math.cos(ang), math.sin(ang)
    for img, (ax, ay), lift, mode in layers:
        base = np.array([track["cx"], track["cy"]])
        sx = 1.0
        if mode != "head":
            # Eyewear, noses and beards need a visible face: skip them for faces
            # turned away or seen side-on, and squeeze them sideways as the head turns.
            frontal = track.get("frontal", 1.0)
            if track.get("via") == "template" or track.get("kind") == "body" or frontal < 0.45:
                continue
            if mode == "eyes":
                base = base + np.array([track.get("eox", 0.0), track.get("eoy", 0.0)]) * d
                sx = frontal
            else:  # "face": hung from the tip of the nose
                base = base + np.array([track.get("nox", 0.0), track.get("noy", 0.7)]) * d
                sx = 0.5 + 0.5 * frontal
        target = base + up * lift * d
        A = np.array([[c, -sn], [sn, c]]) @ np.diag([k * sx, k])
        M = np.hstack([A, (target - A @ np.array([ax, ay], float))[:, None]])
        paste_bgra(frame, img, M)


def render_preview(layers):
    """A hat's layers worn by an invisible face, as one trimmed BGRA image."""
    canvas = np.zeros((1000, 1000, 4), np.uint8)
    face = dict(cx=500, cy=560, d=100, ang=0.0, frontal=1.0, eox=0.0, eoy=0.0,
                nox=0.0, noy=0.65, kind="face", via="face")
    draw_hat(canvas, face, layers)
    ys, xs = np.nonzero(canvas[:, :, 3] > 20)
    return canvas[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


class Snow:
    """Falling snowflakes over the video (Christmas set)."""

    def __init__(self, n=160, seed=0):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.pos = rng.random((n, 2))             # x, y as fractions of the frame
        self.speed = rng.uniform(0.05, 0.16, n)   # frame heights per second
        self.size = rng.choice([1.0, 1.5, 2.0, 2.5, 3.2], n, p=[.3, .3, .2, .12, .08])
        self.phase = rng.uniform(0, 2 * math.pi, n)
        self.t = None

    def draw(self, frame, now):
        dt = 0.0 if self.t is None else min(0.2, max(0.0, now - self.t))
        self.t = now
        self.pos[:, 1] += self.speed * (0.6 + 0.2 * self.size) * dt
        fell = self.pos[:, 1] > 1.02
        self.pos[fell, 1] -= 1.04
        self.pos[fell, 0] = self.rng.random(int(fell.sum()))
        h, w = frame.shape[:2]
        k = w / 640
        xs = (self.pos[:, 0] + 0.012 * np.sin(now * 1.3 + self.phase)) * w
        ys = self.pos[:, 1] * h
        # Flakes drawn into a mask and softened, so tiny ones are round dots
        mask = np.zeros((h, w), np.uint8)
        for x, y, r in zip(xs, ys, self.size):
            cv2.circle(mask, (int(x * 4), int(y * 4)), int(r * k * 4), 255, -1,
                       cv2.LINE_AA, shift=2)
        mask = cv2.GaussianBlur(mask, (0, 0), 0.6 * k + 0.3)
        a = mask.astype(np.float32)[:, :, None] * (0.9 / 255)
        frame[:] = (frame * (1 - a) + 255 * a).astype(np.uint8)


# --------------------------------------------------------------------------
# Toolbar under the video: click a hat to switch.
# --------------------------------------------------------------------------

class Toolbar:
    """The first button switches between the everyday and Christmas sets; the
    rest pick a hat from the current set."""
    COLORS = {"everyday": dict(bg=(45, 45, 45), sel=(90, 160, 60), edge=(110, 110, 110),
                               switch=(75, 75, 75)),
              "christmas": dict(bg=(30, 62, 22), sel=(45, 40, 190), edge=(60, 175, 215),
                                switch=(45, 100, 35))}

    def __init__(self, book, current):
        self.book, self.current = book, current
        self.last = {book.theme: current}  # each set remembers its last pick
        self.size, self.img = (0, 0), None

    @staticmethod
    def height_for(window_h):
        """Toolbar height: 58 px normally, bigger on big/fullscreen windows."""
        return int(min(110, max(58, window_h * 0.075)))

    def other_theme(self):
        return "everyday" if self.book.theme == "christmas" else "christmas"

    def render(self, width, height):
        theme = self.book.theme
        col = self.COLORS[theme]
        other = self.other_theme()
        buttons = [("@switch", HatBook.THEME_LABELS[other])] + self.book.styles
        bw = width / len(buttons)
        k = height / 58.0
        bar = np.full((height, width, 3), col["bg"], np.uint8)
        if theme == "christmas":  # candy-cane stripe along the top
            sh = max(3, int(3 * k))
            for x in range(-sh * 4, width, sh * 4):
                cv2.fillPoly(bar, [np.array([(x, 0), (x + sh * 2, 0), (x + sh * 3, sh),
                                             (x + sh, sh)], np.int32)], (40, 40, 210))
                cv2.fillPoly(bar, [np.array([(x + sh * 2, 0), (x + sh * 4, 0),
                                             (x + sh * 5, sh), (x + sh * 3, sh)], np.int32)],
                             (245, 245, 245))
        top = int(4 * k) if theme == "christmas" else 0
        thumb_h = int(30 * k) - top // 2
        for i, (key, label) in enumerate(buttons):
            x0, x1 = int(i * bw), int((i + 1) * bw)
            if i == 0:
                cv2.rectangle(bar, (x0 + 2, top + 2), (x1 - 3, height - 3), col["switch"], -1)
                th = self.book.thumbnail(None, (int(bw) - 10, thumb_h),
                                         img=self.book.icons[other])
                text = f"t {label}" if bw >= 70 else label
            else:
                if key == self.current:
                    cv2.rectangle(bar, (x0 + 2, top + 2), (x1 - 3, height - 3), col["sel"], -1)
                th = self.book.thumbnail(key, (int(bw) - 10, thumb_h))
                text = f"{i} {label}" if bw >= 70 and i <= 9 else label
            cv2.rectangle(bar, (x0 + 2, top + 2), (x1 - 3, height - 3), col["edge"], 1)
            tx = x0 + (x1 - x0 - th.shape[1]) // 2
            ty = top + int(5 * k) + (thumb_h - th.shape[0])
            paste_bgra(bar, th, np.array([[1, 0, tx], [0, 1, ty]], float))
            fs = 0.45 * k
            tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0][0]
            fs = min(fs, fs * (bw - 8) / max(1, tw))  # shrink to fit the button
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            cv2.putText(bar, text, (x0 + max(3, (x1 - x0 - tw) // 2), height - int(9 * k)),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, (240, 240, 240), max(1, int(k)),
                        cv2.LINE_AA)
        self.size, self.img = (width, height), bar

    def get(self, width, height=58):
        if self.img is None or (width, height) != self.size:
            self.render(width, height)
        return self.img

    def select(self, key):
        if key in self.book.names() and key != self.current:
            self.current = key
            self.img = None
            print("Hat:", key)

    def set_theme(self, theme):
        if theme == self.book.theme:
            return
        self.last[self.book.theme] = self.current
        self.book.theme = theme
        self.current = self.last.get(theme, self.book.names()[0])
        self.img = None
        print(f"Set: {theme}, hat: {self.current}")

    def click(self, x):
        names = self.book.names()
        if self.size[0]:
            i = min(len(names), int(x * (len(names) + 1) / self.size[0]))
            if i == 0:
                self.set_theme(self.other_theme())
            else:
                self.select(names[i - 1])


def compose_view(frame, toolbar, W, H):
    """Fit the video into a W x H window (black bars, no stretching) above the toolbar."""
    tb_h = Toolbar.height_for(H)
    vh = max(1, H - tb_h)
    fh, fw = frame.shape[:2]
    k = min(W / fw, vh / fh)
    nw, nh = max(1, int(fw * k)), max(1, int(fh * k))
    interp = cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR
    if (nw, nh) == (W, vh):
        video = cv2.resize(frame, (nw, nh), interpolation=interp) if k != 1 else frame
        return np.vstack([video, toolbar.get(W, tb_h)]), vh
    view = np.zeros((H, W, 3), np.uint8)
    ox, oy = (W - nw) // 2, (vh - nh) // 2
    view[oy:oy + nh, ox:ox + nw] = cv2.resize(frame, (nw, nh), interpolation=interp)
    view[vh:] = toolbar.get(W, tb_h)
    return view, vh


# --------------------------------------------------------------------------

def main():
    args = parse_args()
    book = HatBook()
    book.theme = season_theme() if args.theme == "auto" else args.theme
    hat = (args.hat or "").lower()
    if hat and hat != "mix":
        if book.theme_of(hat) is None:
            choices = [k for st in book.themed.values() for k, _ in st] + ["mix"]
            raise SystemExit(f"Unknown hat '{args.hat}'. Choices: {', '.join(choices)}")
        book.theme = book.theme_of(hat)
    hat = hat or book.names()[0]
    snow, snow_on = Snow(), not args.no_snow

    face_det = make_face_detector(args)
    body_det = BodyDetector() if args.bodies else None
    confirm = args.confirm or (2 if isinstance(face_det, YuNetDetector) else 3)
    print(f"Face detector: {face_det.name}" + (" + bodies" if body_det else ""))

    grabber = FrameGrabber(args.source)
    grabber.start()
    detector = DetectorThread(grabber, face_det, body_det, args.det_width)
    detector.start()

    headless = args.headless
    if headless:
        os.makedirs(args.outdir, exist_ok=True)
    toolbar = Toolbar(book, hat)
    tracker = Tracker(confirm=confirm, turn_hold=args.turn_hold)
    show_debug = args.debug
    window = "Hat Cam"
    window_ready = False
    ui = dict(video_h=10 ** 9, fullscreen=args.fullscreen, toggle=False)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and y >= ui["video_h"]:
            toolbar.click(x)
        elif event == cv2.EVENT_LBUTTONDBLCLK and y < ui["video_h"]:
            ui["toggle"] = True

    def set_fullscreen(on):
        ui["fullscreen"] = on
        cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)

    last_save, fps, t_prev, seq, det_id = 0.0, 0.0, time.time(), 0, 0
    print("Running. " + ("Saving frames to " + args.outdir if headless
                         else "Click a hat or press 1-9, t = Christmas/everyday, f = fullscreen, q to quit."))
    try:
        while True:
            frame, new_seq = grabber.wait_newer(seq, timeout=1.0)
            if frame is None or new_seq == seq:
                if not headless and window_ready and (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
                continue
            seq = new_seq
            now = time.time()

            scale = min(1.0, args.width / frame.shape[1])
            frame = (cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                     if scale < 1 else frame.copy())

            rid, heads = detector.poll(det_id)
            if rid != det_id and heads is not None:
                det_id = rid
                tracker.update([dict(h, cx=h["cx"] * scale, cy=h["cy"] * scale,
                                     d=h["d"] * scale,
                                     box=tuple(v * scale for v in h["box"]))
                                for h in heads], now,
                               cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            elif now - max((t["seen"] for t in tracker.tracks), default=now) > tracker.hold:
                tracker.update([], now)  # detector stalled: let old hats expire

            if show_debug:
                for t in tracker.tracks:
                    x, y, w, h = (int(v) for v in t["box"])
                    col = ((0, 0, 255) if t["hits"] < confirm else
                           (0, 200, 255) if t.get("via") == "template" else (0, 255, 0))
                    cv2.rectangle(frame, (x, y), (x + w, y + h), col, 1)
                    cv2.circle(frame, (int(t["cx"]), int(t["cy"])), 2, col, -1)
            for t in tracker.visible(now):
                draw_hat(frame, t, book.get(toolbar.current, t["id"]))
            if snow_on and book.theme == "christmas":
                snow.draw(frame, now)

            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now
            cv2.putText(frame, f"{fps:4.1f} fps  det {detector.fps:4.1f}/s  "
                               f"hats: {len(tracker.visible(now))}", (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

            if not headless:
                try:
                    if not window_ready:
                        # Resizable window without OpenCV's own toolbar/status bar; the
                        # video is letterboxed by compose_view so it never stretches.
                        cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO
                                        | cv2.WINDOW_GUI_NORMAL)
                        cv2.resizeWindow(window, frame.shape[1], frame.shape[0] + 58)
                        cv2.setMouseCallback(window, on_mouse)
                        window_ready = True
                        if ui["fullscreen"]:
                            set_fullscreen(True)
                        W, H = frame.shape[1], frame.shape[0] + 58
                    else:
                        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                            break  # window closed with its X button
                        _, _, W, H = cv2.getWindowImageRect(window)
                        if W < 50 or H < 80:
                            W, H = frame.shape[1], frame.shape[0] + 58
                    view, ui["video_h"] = compose_view(frame, toolbar, W, H)
                    cv2.imshow(window, view)
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error:
                    print("No display available (headless OpenCV or no X). "
                          f"Switching to saving frames in {args.outdir}/")
                    headless = True
                    os.makedirs(args.outdir, exist_ok=True)
                    continue
                if key == 27 and ui["fullscreen"]:
                    set_fullscreen(False)
                elif key in (ord("q"), 27):
                    break
                if key == ord("f") or ui["toggle"]:
                    ui["toggle"] = False
                    set_fullscreen(not ui["fullscreen"])
                names = book.names()
                if ord("1") <= key <= ord("9") and key - ord("1") < len(names):
                    toolbar.select(names[key - ord("1")])
                elif key == ord("h"):
                    toolbar.select(names[(names.index(toolbar.current) + 1) % len(names)])
                elif key == ord("t"):
                    toolbar.set_theme(toolbar.other_theme())
                elif key == ord("n"):
                    snow_on = not snow_on
                elif key == ord("d"):
                    show_debug = not show_debug
                elif key == ord("s"):
                    name = time.strftime("hat_%Y%m%d_%H%M%S.jpg")
                    cv2.imwrite(name, frame)
                    print("Saved", name)
            elif now - last_save >= args.save_every:
                cv2.imwrite(os.path.join(args.outdir, "latest.jpg"), frame)
                if tracker.visible(now):
                    cv2.imwrite(os.path.join(args.outdir,
                                             time.strftime("hat_%H%M%S.jpg")), frame)
                last_save = now
    finally:
        grabber.stop()
        detector.running = False
        detector.join(timeout=2)
        grabber.join(timeout=2)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
