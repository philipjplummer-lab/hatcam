#!/usr/bin/env python3
"""
hat_cam.py - put party hats on anyone who walks in front of the Elegoo car camera.

Usage:
    python hat_cam.py                      # Elegoo ESP32-CAM stream (default URL)
    python hat_cam.py --source 0           # laptop webcam, for testing at your desk
    python hat_cam.py --source http://192.168.4.1:81/stream
    python hat_cam.py --headless           # no window; saves frames to ./hat_frames/

Keys (window mode): q or Esc = quit, s = save a snapshot.

Needs only OpenCV (opencv-python or opencv-python-headless) and numpy,
which pip installs along with OpenCV. The face model ships inside OpenCV.
"""
import argparse
import os
import time

import cv2
import numpy as np

DEFAULT_URL = "http://192.168.4.1:81/stream"
HAT_COLORS = [(60, 60, 230), (230, 160, 40), (60, 200, 60), (200, 60, 200)]  # BGR


def parse_args():
    p = argparse.ArgumentParser(description="Party hats on faces from the Elegoo camera")
    p.add_argument("--source", default=DEFAULT_URL,
                   help="stream URL, video file, or webcam index like 0")
    p.add_argument("--headless", action="store_true",
                   help="no display window; write frames to --outdir instead")
    p.add_argument("--outdir", default="hat_frames", help="folder for saved frames")
    p.add_argument("--save-every", type=float, default=1.0,
                   help="headless mode: seconds between saved frames")
    p.add_argument("--width", type=int, default=480,
                   help="resize frames to this width before detecting (smaller = faster)")
    p.add_argument("--bodies", action="store_true",
                   help="also detect whole people (slower), for when faces are turned away")
    return p.parse_args()


def find_face_model():
    """Locate the Haar face model: pip OpenCV, distro (dnf/EPEL) OpenCV, or this folder."""
    name = "haarcascade_frontalface_default.xml"
    dirs = []
    data = getattr(cv2, "data", None)
    if data is not None and hasattr(data, "haarcascades"):
        dirs.append(data.haarcascades)
    here = os.path.dirname(os.path.abspath(__file__))
    dirs += [here,
             "/usr/share/opencv4/haarcascades", "/usr/share/OpenCV/haarcascades",
             "/usr/share/opencv/haarcascades", "/usr/local/share/opencv4/haarcascades"]
    for d in dirs:
        path = os.path.join(d, name)
        if os.path.isfile(path):
            return path
    return None


def open_source(src):
    """Open a webcam index, file or network stream."""
    if isinstance(src, str) and src.isdigit():
        src = int(src)
    cap = cv2.VideoCapture(src)
    if isinstance(src, str) and src.startswith("http"):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low on the MJPEG stream
    return cap


def draw_hat(frame, x, y, w, h, color):
    """Draw a striped party hat sitting on top of a face box (x, y, w, h)."""
    hat_w = int(w * 1.0)
    hat_h = int(h * 1.1)
    base_y = y + int(h * 0.12)  # sit slightly into the hairline
    left = x + (w - hat_w) // 2
    right = left + hat_w
    tip = (x + w // 2, base_y - hat_h)

    overlay = frame.copy()
    cone = np.array([(left, base_y), (right, base_y), tip], np.int32)
    cv2.fillPoly(overlay, [cone], color)

    # Diagonal stripes, clipped to the cone with a mask
    mask = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillPoly(mask, [cone], 255)
    stripes = overlay.copy()
    step = max(6, hat_w // 5)
    for k in range(-hat_h, hat_w + hat_h, step):
        cv2.line(stripes, (left + k, base_y), (left + k + hat_h, base_y - hat_h),
                 (255, 255, 255), max(2, step // 3))
    overlay[mask > 0] = stripes[mask > 0]

    # Brim and pom-pom
    cv2.ellipse(overlay, (x + w // 2, base_y), (hat_w // 2 + 4, max(3, h // 14)),
                0, 0, 360, (255, 255, 255), -1)
    cv2.circle(overlay, tip, max(5, w // 9), (0, 220, 255), -1)

    cv2.addWeighted(overlay, 0.9, frame, 0.1, 0, dst=frame)
    cv2.polylines(frame, [cone], True, (40, 40, 40), 1, cv2.LINE_AA)


class Smoother:
    """Match boxes to last frame's boxes and average them so hats don't jitter."""

    def __init__(self, alpha=0.5, max_missing=5):
        self.tracks = []  # dicts: box (np.array), missing, color
        self.alpha = alpha
        self.max_missing = max_missing
        self.next_color = 0

    def update(self, boxes):
        used = set()
        for t in self.tracks:
            best, best_d = None, 1e9
            cx, cy = t["box"][0] + t["box"][2] / 2, t["box"][1] + t["box"][3] / 2
            for i, b in enumerate(boxes):
                if i in used:
                    continue
                d = abs(b[0] + b[2] / 2 - cx) + abs(b[1] + b[3] / 2 - cy)
                if d < best_d and d < t["box"][2]:
                    best, best_d = i, d
            if best is None:
                t["missing"] += 1
            else:
                used.add(best)
                t["box"] = self.alpha * np.array(boxes[best], float) + (1 - self.alpha) * t["box"]
                t["missing"] = 0
        for i, b in enumerate(boxes):
            if i not in used:
                self.tracks.append({"box": np.array(b, float), "missing": 0,
                                    "color": HAT_COLORS[self.next_color % len(HAT_COLORS)]})
                self.next_color += 1
        self.tracks = [t for t in self.tracks if t["missing"] <= self.max_missing]
        return [(t["box"].astype(int), t["color"]) for t in self.tracks]


def main():
    args = parse_args()

    face_xml = find_face_model()
    faces_model = cv2.CascadeClassifier(face_xml) if face_xml else None
    if faces_model is None or faces_model.empty():
        raise SystemExit(
            "Could not find haarcascade_frontalface_default.xml.\n"
            f"This cv2 is from: {getattr(cv2, '__file__', '?')}\n"
            "Fix: activate your venv and run 'pip install opencv-python', or put the\n"
            "XML file next to this script.")

    hog = None
    if args.bodies:
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    cap = open_source(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {args.source}. Is your laptop on the car's "
                         "ELEGOO Wi-Fi, and does the URL load in a browser?")

    headless = args.headless
    if headless:
        os.makedirs(args.outdir, exist_ok=True)

    smoother = Smoother()
    last_save, fps, t_prev, fails = 0.0, 0.0, time.time(), 0
    print("Running. " + ("Saving frames to " + args.outdir if headless else "Press q to quit."))

    while True:
        ok, frame = cap.read()
        if not ok:
            fails += 1
            if fails > 30:  # stream dropped: try to reconnect
                print("Stream lost, reconnecting...")
                cap.release()
                time.sleep(1)
                cap = open_source(args.source)
                fails = 0
            continue
        fails = 0

        scale = args.width / frame.shape[1]
        if scale < 1:
            frame = cv2.resize(frame, None, fx=scale, fy=scale)

        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        min_face = max(24, frame.shape[1] // 16)
        faces = faces_model.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5,
                                             minSize=(min_face, min_face))
        boxes = [tuple(f) for f in faces]

        if hog is not None:
            people, _ = hog.detectMultiScale(frame, winStride=(8, 8), scale=1.05)
            for (px, py, pw, ph) in people:
                # Skip bodies that already have a face inside them
                if any(px <= fx + fw / 2 <= px + pw and py <= fy <= py + ph / 2
                       for (fx, fy, fw, fh) in boxes):
                    continue
                hw = int(pw * 0.4)  # estimate the head at the top of the body box
                boxes.append((px + (pw - hw) // 2, py + int(ph * 0.04), hw, hw))

        for (x, y, w, h), color in smoother.update(boxes):
            draw_hat(frame, x, y, w, h, color)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
        t_prev = now
        cv2.putText(frame, f"{fps:4.1f} fps  hats: {len(smoother.tracks)}", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

        if not headless:
            try:
                cv2.imshow("Hat Cam", frame)
                key = cv2.waitKey(1) & 0xFF
            except cv2.error:
                print("No display available (headless OpenCV or no X). "
                      f"Switching to saving frames in {args.outdir}/")
                headless = True
                os.makedirs(args.outdir, exist_ok=True)
                continue
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                name = time.strftime("hat_%Y%m%d_%H%M%S.jpg")
                cv2.imwrite(name, frame)
                print("Saved", name)
        elif now - last_save >= args.save_every:
            cv2.imwrite(os.path.join(args.outdir, "latest.jpg"), frame)
            if len(smoother.tracks):
                cv2.imwrite(os.path.join(args.outdir,
                                         time.strftime("hat_%H%M%S.jpg")), frame)
            last_save = now

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
