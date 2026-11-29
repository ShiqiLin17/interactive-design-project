"""Draw — draw something in the air with your finger and it comes alive.

Point your index finger (other fingers curled) to draw. Lower it to finish.
  a fish        -> becomes a 3D fish that swims around
  a flower      -> a stem grows from the bottom and it blooms
  any shape     -> a squishy 3D blob that falls and bounces
  an open line  -> a bouncy noodle
Pinch (thumb + index) on anything to grab it, move it, and let go mid-swing to throw it.
Pinch the same thing with both hands and pull apart to stretch it (twist to turn it).
Grab a flower to pluck it.

Keys: C clear · Z undo · P screenshot · E beauty filter · V switch camera · H help · F fullscreen · Q quit
"""
import json
import math
import os
import ssl
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOG = os.path.join(os.path.dirname(HERE), "christmas-fog-window")   # shared: beauty filter, fonts
sys.path.insert(0, FOG)

import shapes  # noqa: E402

try:
    import text  # noqa: E402  (nice fonts, from christmas-fog-window)
except Exception:
    text = None

# ---------------------------------------------------------------- settings
CAMERA_INDEX = None          # None = remember your last choice (V to switch), or prefer the laptop camera
WIDTH, HEIGHT = 1280, 720
BEAUTY_FILTER = True         # Shiqi's Douyin-style filter (E toggles)
GRAVITY = 1700               # pixels / second²
BOUNCE = 0.55                # how much a bounce keeps (0 = thud, 1 = superball)
MAX_THINGS = 14
PINCH_ON, PINCH_OFF = 0.33, 0.5
INK = (255, 190, 235)        # glow color of the line you draw (BGR)

CAMERA_FILE = os.path.join(HERE, ".camera")
SHOTS = os.path.join(HERE, "screenshots")
MODELS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                            "hand_landmarker/float16/latest/hand_landmarker.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                            "face_landmarker/float16/latest/face_landmarker.task",
}


# ---------------------------------------------------------------- helpers
def download_model(name):
    for folder in (HERE, FOG, os.path.join(os.path.dirname(HERE), "air-throw")):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return path
    path = os.path.join(HERE, name)
    print(f"Downloading {name} (first run only)...")
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()
    with urllib.request.urlopen(MODELS[name], context=ctx) as r, open(path, "wb") as f:
        f.write(r.read())
    return path


def paste(frame, rgba, cx, cy, opacity=1.0):
    h, w = rgba.shape[:2]
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(frame.shape[1], x0 + w), min(frame.shape[0], y0 + h)
    if X1 <= X0 or Y1 <= Y0:
        return
    s = rgba[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    a = s[..., 3:4].astype(np.float32) * (opacity / 255)
    roi = frame[Y0:Y1, X0:X1]
    roi[:] = (s[..., :3] * a + roi * (1 - a)).astype(np.uint8)


def transform(rgba, angle, sx, sy):
    """Rotate (degrees) and scale a sprite about its center; returns a new sprite big enough to hold it."""
    h, w = rgba.shape[:2]
    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)
    M = np.array([[ca * sx, -sa * sy], [sa * sx, ca * sy]], np.float32)
    corners = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]], np.float32) @ M.T
    W2 = int(math.ceil(corners[:, 0].max() - corners[:, 0].min())) + 2
    H2 = int(math.ceil(corners[:, 1].max() - corners[:, 1].min())) + 2
    t = np.array([W2 / 2, H2 / 2]) - M @ np.array([w / 2, h / 2])
    A = np.hstack([M, t[:, None]]).astype(np.float32)
    return cv2.warpAffine(rgba, A, (W2, H2), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def ease_back(k):
    k = min(max(k, 0.0), 1.0)
    c = 1.9
    return 1 + (c + 1) * (k - 1) ** 3 + c * (k - 1) ** 2


def hand_size(lm):
    return float(np.linalg.norm(lm[0] - lm[9])) + 1e-6


def is_pointing(lm):
    """Index finger out, middle and ring curled: drawing pose."""
    w = lm[0]
    out = lambda tip, pip: np.linalg.norm(lm[tip] - w) > np.linalg.norm(lm[pip] - w) * 1.12
    curled = lambda tip, pip: np.linalg.norm(lm[tip] - w) < np.linalg.norm(lm[pip] - w) * 1.08
    return out(8, 6) and curled(12, 10) and curled(16, 14)


# ---------------------------------------------------------------- light (same idea as the fog window)
class LightFix:
    def __init__(self):
        self.gain = np.ones(3, np.float32)
        self.gamma, self.lum = 1.0, 0.45
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))
        self.x = np.arange(256, dtype=np.float32) / 255

    def measure(self, frame):
        small = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
        px = small.reshape(-1, 3)
        keep = (px.mean(1) > 8) & (px.mean(1) < 248)
        px = px[keep] if keep.sum() > 200 else px
        means = px.mean(0) + 1e-3
        gain = np.clip(means.mean() / means, 0.55, 1.9)
        lum = float(np.clip((small.reshape(-1, 3) * gain).mean() / 255, 0.02, 0.98))
        gamma = float(np.clip(math.log(0.45) / math.log(lum), 0.4, 2.2))
        a = 0.12
        self.gain = self.gain * (1 - a) + gain * a
        self.gamma = self.gamma * (1 - a) + gamma * a
        self.lum = self.lum * (1 - a) + lum * a

    def for_tracking(self, frame):
        small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        lut = np.stack([np.clip(np.clip(self.x * g, 0, 1) ** self.gamma * 255, 0, 255) for g in self.gain], 1)
        out = cv2.LUT(small, lut.astype(np.uint8).reshape(256, 1, 3))
        if self.lum < 0.25 or self.lum > 0.7 or float(np.abs(self.gain - 1).max()) > 0.25:
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            lab[..., 0] = self.clahe.apply(lab[..., 0])
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return out


class Tracker(threading.Thread):
    """Camera + hand/face tracking in the background (hands every frame, face every other frame)."""

    def __init__(self, cap, w, h, hand_lm, face_lm, mp):
        super().__init__(daemon=True)
        self.cap, self.w, self.h, self.hand_lm, self.face_lm, self.mp = cap, w, h, hand_lm, face_lm, mp
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.latest, self.seq, self.running = None, 0, True
        self.t0, self.last_ts, self.n, self.face_last = time.time(), -1, 0, None
        self.light = LightFix()

    def run(self):
        while self.running:
            with self.lock:
                cap = self.cap
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            if frame.shape[:2] != (self.h, self.w):
                frame = cv2.resize(frame, (self.w, self.h))
            frame = cv2.flip(frame, 1)
            now = time.time()
            ts = max(int((now - self.t0) * 1000), self.last_ts + 1)
            self.last_ts = ts
            self.light.measure(frame)
            seen = self.light.for_tracking(frame)
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(seen, cv2.COLOR_BGR2RGB))
            hands = self.hand_lm.detect_for_video(img, ts)
            self.n += 1
            if self.face_lm and (self.face_last is None or self.n % 2 == 0):
                self.face_last = self.face_lm.detect_for_video(img, ts)
            with self.cond:
                self.latest = (frame, hands, self.face_last, now)
                self.seq += 1
                self.cond.notify_all()

    def get(self, last_seq, timeout=1.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq or not self.running, timeout)
            return (self.seq, self.latest) if self.seq != last_seq else (last_seq, None)

    def stop(self):
        self.running = False
        self.join(timeout=2)


def pick_camera():
    root = os.path.dirname(HERE)
    for path in (CAMERA_FILE, os.path.join(root, "christmas-fog-window", ".camera"),
                 os.path.join(root, "air-throw", ".camera"), os.path.join(root, "color-palette", ".camera")):
        try:                                   # your choice here, or the one you picked in another project
            with open(path) as f:
                return int(f.read().strip())
        except (OSError, ValueError):
            pass
    if sys.platform == "darwin":
        try:
            import subprocess
            info = subprocess.run(["system_profiler", "SPCameraDataType", "-json"], capture_output=True,
                                  text=True, timeout=8).stdout
            names = [c.get("_name", "") for c in json.loads(info).get("SPCameraDataType", [])]
            for i, name in enumerate(names):
                if any(k in name.lower() for k in ("facetime", "built-in", "macbook")):
                    return i
        except Exception:
            pass
    return 0


def open_camera(index):
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


# ---------------------------------------------------------------- living things
class Thing:
    def __init__(self, kind, info, now, rng):
        self.kind = kind
        self.info = info
        self.sprite = info["sprite"]
        self.x, self.y = float(info["center"][0]), float(info["center"][1])
        self.vx = self.vy = 0.0
        self.angle, self.av = 0.0, 0.0
        self.scale = 1.0
        self.squash, self.squash_t = 0.0, 0.0
        self.r = info["radius"]
        self.born = now
        self.held_by = set()
        self.facing = 1
        self.phase = rng.uniform(0, 6.28)
        self.heading = rng.uniform(-0.5, 0.5) + (0 if rng.random() < 0.5 else math.pi)
        self.cache = None
        if kind == "fish":
            self.facing = 1 if math.cos(self.heading) >= 0 else -1
        if kind == "flower":
            self.base_x = self.x
            self.stem_len = None      # set when the floor is known

    @property
    def held(self):
        return bool(self.held_by)

    def radius(self):
        return self.r * self.scale

    def contains(self, p, extra=0.0):
        return math.hypot(p[0] - self.x, p[1] - self.y) < self.radius() + extra


class App:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.floor = h - 34
        self.things = []
        self.rng = np.random.default_rng()
        self.hands = {}          # label -> state
        self.particles = []
        self.fading = []         # finished strokes glowing away: (points, time)
        self.toast = ("", 0.0)
        self.show_help_until = time.time() + 9
        self.help_on = False
        self.leaf = shapes.leaf_sprite()
        self.facefx = None
        if BEAUTY_FILTER:
            try:
                from facefx import FaceFX
                self.facefx = FaceFX()
                self.facefx.acc = 0
            except Exception as e:
                print("Beauty filter unavailable:", e)
        self.filter_on = self.facefx is not None

    def say(self, msg, now):
        self.toast = (msg, now)

    # ---------- hands
    def update_hands(self, hands, now):
        seen = set()
        for label, lm in hands:
            if label in seen:
                continue
            seen.add(label)
            st = self.hands.setdefault(label, {"stroke": [], "last_point": -1.0, "pinch": False, "hold": None,
                                               "tip": None, "pen": None})
            size = hand_size(lm)
            tip = lm[8]
            # steady pen: smooth more when slow, follow fast when fast
            if st["tip"] is None:
                st["tip"] = tip.copy()
            else:
                sp = np.linalg.norm(tip - st["tip"]) / size
                a = float(np.clip(0.3 + sp * 2.5, 0.3, 0.9))
                st["tip"] = st["tip"] + (tip - st["tip"]) * a
            pd = np.linalg.norm(lm[4] - lm[8]) / size
            pinch = pd < (PINCH_OFF if st["pinch"] else PINCH_ON)
            pp = (lm[4] + lm[8]) / 2
            st["pp"] = pp
            st["size"] = size
            if pinch and not st["pinch"]:
                self._grab(label, st, pp, now)
            elif pinch and st["hold"] is not None:
                self._drag(label, st, pp, now)
            elif not pinch and st["pinch"]:
                self._release(label, st, now)
            st["pinch"] = pinch
            # drawing
            pointing = (not pinch) and is_pointing(lm)
            st["pen"] = st["tip"].copy() if pointing else None
            if pointing:
                p = st["tip"]
                if not st["stroke"] or np.linalg.norm(p - st["stroke"][-1]) > 2.5:
                    st["stroke"].append(p.copy())
                st["last_point"] = now
            elif st["stroke"] and now - st["last_point"] > 0.18:
                self._finish(st["stroke"], now)
                st["stroke"] = []
        for label in list(self.hands):
            if label not in seen:
                st = self.hands[label]
                if st["pinch"]:
                    self._release(label, st, now, throw=False)
                if st["stroke"] and now - st["last_point"] > 0.35:
                    self._finish(st["stroke"], now)
                    st["stroke"] = []
                if now - st["last_point"] > 0.4 and not st["stroke"]:
                    del self.hands[label]

    def _grab(self, label, st, pp, now):
        for t in reversed(self.things):
            if t.contains(pp, st["size"] * 0.3):
                if t.kind == "flower" and not t.held:
                    t.kind = "cut"                       # pluck it
                    t.vx = t.vy = 0
                    self.say("plucked!", now)
                    self._burst(t.x, t.y, 10, now)
                self.things.remove(t)
                self.things.append(t)
                t.held_by.add(label)
                st["hold"] = t
                st["off"] = np.array([t.x - pp[0], t.y - pp[1]])
                st["hist"] = [(now, pp[0], pp[1])]
                others = [l for l in t.held_by if l != label]
                if others:                              # second hand: stretch mode
                    o = self.hands[others[0]]
                    v = pp - o["pp"]
                    st["stretch"] = (np.linalg.norm(v) + 1e-6, math.atan2(v[1], v[0]), t.scale, t.angle, others[0])
                else:
                    st["stretch"] = None
                return

    def _drag(self, label, st, pp, now):
        t = st["hold"]
        st["hist"].append((now, pp[0], pp[1]))
        del st["hist"][:-8]
        other = next((l for l in t.held_by if l != label), None)
        if other is not None and other in self.hands and self.hands[other].get("pp") is not None:
            o = self.hands[other]["pp"]
            v = pp - o
            if st.get("stretch") is None:
                st["stretch"] = (np.linalg.norm(v) + 1e-6, math.atan2(v[1], v[0]), t.scale, t.angle, other)
            d0, a0, s0, ang0, _ = st["stretch"]
            t.scale = float(np.clip(s0 * np.linalg.norm(v) / d0, 0.35, 3.2))
            t.angle = ang0 + math.degrees(math.atan2(v[1], v[0]) - a0)
            t.x, t.y = (pp[0] + o[0]) / 2, (pp[1] + o[1]) / 2
            t.cache = None
        else:
            st["stretch"] = None
            t.x, t.y = pp[0] + st["off"][0], pp[1] + st["off"][1]
        t.vx = t.vy = 0

    def _release(self, label, st, now, throw=True):
        t = st.get("hold")
        st["hold"] = None
        if t is None:
            return
        t.held_by.discard(label)
        if t.held:                                     # the other hand still has it: hold with that one
            o = self.hands.get(next(iter(t.held_by)))
            if o is not None and o.get("pp") is not None:
                o["off"] = np.array([t.x - o["pp"][0], t.y - o["pp"][1]])
                o["stretch"] = None
            return
        hist = st.get("hist") or []
        if throw and len(hist) >= 3:
            recent = [h for h in hist if now - h[0] < 0.12] or hist[-3:]
            (t0, x0, y0), (t1, x1, y1) = recent[0], recent[-1]
            dt = max(t1 - t0, 1e-3)
            vx, vy = (x1 - x0) / dt, (y1 - y0) / dt
            sp = math.hypot(vx, vy)
            if sp > 2600:
                vx, vy = vx / sp * 2600, vy / sp * 2600
            t.vx, t.vy = vx, vy
            t.av = vx * 0.25
            if t.kind == "fish" and sp > 60:
                t.heading = math.atan2(vy, vx)

    # ---------- strokes come alive
    def _finish(self, stroke, now):
        pts = np.array(stroke, np.float32)
        if len(pts) < 6 or shapes.length(pts) < 70:
            return
        kind = shapes.classify(pts)
        try:
            info = shapes.build(kind, pts, self.rng)
        except Exception as e:
            print("Couldn't build that one:", e)
            return
        t = Thing(kind, info, now, self.rng)
        if kind == "flower":
            t.stem_len = float(np.clip(self.floor - t.y, 90, self.floor - 60))
        self.things.append(t)
        if len(self.things) > MAX_THINGS:
            gone = next((x for x in self.things if not x.held), None)
            if gone:
                self.things.remove(gone)
        self.fading.append((pts, now))
        self._burst(t.x, t.y, 22, now)
        self.say({"fish": "a fish!", "flower": "a flower!", "blob": "it's alive!", "noodle": "noodle!"}[kind], now)

    def _burst(self, x, y, n, now):
        for _ in range(n):
            a, s = self.rng.uniform(0, 6.28), self.rng.uniform(120, 420)
            col = tuple(int(c) for c in self.rng.choice([(255, 255, 255), (220, 200, 255), (200, 240, 255), (255, 220, 240)]))
            self.particles.append([x, y, math.cos(a) * s, math.sin(a) * s, now, self.rng.uniform(0.4, 0.8), col])

    # ---------- physics
    def step(self, now, dt):
        floor = self.floor
        for t in self.things:
            if t.held:
                continue
            if t.kind == "fish":
                self._swim(t, now, dt)
                continue
            if t.kind == "flower":
                continue
            t.vy += GRAVITY * dt
            t.vx *= 1 - 0.25 * dt
            t.x += t.vx * dt
            t.y += t.vy * dt
            t.angle += t.av * dt
            r = t.radius() * 0.9
            if t.y + r > floor:
                t.y = floor - r
                if t.vy > 0:
                    if t.vy > 150:
                        t.squash, t.squash_t = min(0.32, t.vy / 3500), now
                    t.vy = -t.vy * BOUNCE
                    if abs(t.vy) < 70:
                        t.vy = 0
                t.vx *= 1 - 3.0 * dt                    # rolling friction
                t.av = t.vx / max(r, 1) * 57.3          # roll
            if t.x - r < 0 and t.vx < 0:
                t.x, t.vx = r, -t.vx * 0.6
            if t.x + r > self.w and t.vx > 0:
                t.x, t.vx = self.w - r, -t.vx * 0.6
            if t.y - r < -300:
                t.y, t.vy = -300 + r, abs(t.vy) * 0.3
            t.av *= 1 - 0.8 * dt
        # bump into each other
        bodies = [t for t in self.things if t.kind in ("blob", "noodle", "cut")]
        for i in range(len(bodies)):
            for j in range(i + 1, len(bodies)):
                a, b = bodies[i], bodies[j]
                d = np.array([b.x - a.x, b.y - a.y])
                dist = float(np.linalg.norm(d)) + 1e-6
                overlap = a.radius() * 0.85 + b.radius() * 0.85 - dist
                if overlap <= 0:
                    continue
                n = d / dist
                ma, mb = (0.0 if a.held else 1.0), (0.0 if b.held else 1.0)
                if ma + mb == 0:
                    continue
                a.x -= n[0] * overlap * ma / (ma + mb)
                a.y -= n[1] * overlap * ma / (ma + mb)
                b.x += n[0] * overlap * mb / (ma + mb)
                b.y += n[1] * overlap * mb / (ma + mb)
                rel = (b.vx - a.vx) * n[0] + (b.vy - a.vy) * n[1]
                if rel < 0:
                    j_ = -(1 + 0.5) * rel / (ma + mb)
                    a.vx -= j_ * n[0] * ma
                    a.vy -= j_ * n[1] * ma
                    b.vx += j_ * n[0] * mb
                    b.vy += j_ * n[1] * mb
        for p in self.particles:
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[2] *= 1 - 2.5 * dt
            p[3] = p[3] * (1 - 2.5 * dt) + 120 * dt
        self.particles = [p for p in self.particles if now - p[4] < p[5]]
        self.fading = [f for f in self.fading if now - f[1] < 0.5]

    def _swim(self, t, now, dt):
        speed = math.hypot(t.vx, t.vy)
        cruise = 140 + 40 * math.sin(now * 0.7 + t.phase)
        # wander, and turn away from the edges
        t.heading += math.sin(now * 0.9 + t.phase * 3) * 0.6 * dt
        m = 110
        hx, hy = math.cos(t.heading), math.sin(t.heading)
        if t.x < m:
            hx += (m - t.x) / m * 2
        if t.x > self.w - m:
            hx -= (t.x - (self.w - m)) / m * 2
        if t.y < 90:
            hy += (90 - t.y) / 90 * 2
        if t.y > self.floor - 90:
            hy -= (t.y - (self.floor - 90)) / 90 * 2
        hy = float(np.clip(hy, -0.6, 0.6)) if 90 < t.y < self.floor - 90 else hy
        target = math.atan2(hy, hx)
        dh = math.atan2(math.sin(target - t.heading), math.cos(target - t.heading))
        t.heading += dh * min(1.0, 2.5 * dt)
        # thrown fish slow down to cruising speed
        new_speed = speed + (cruise - speed) * min(1.0, 1.4 * dt)
        if speed > 1:
            dirx, diry = t.vx / speed, t.vy / speed
            k = min(1.0, 2.0 * dt)
            dirx, diry = dirx * (1 - k) + math.cos(t.heading) * k, diry * (1 - k) + math.sin(t.heading) * k
            nrm = math.hypot(dirx, diry) + 1e-6
            t.vx, t.vy = dirx / nrm * new_speed, diry / nrm * new_speed
        else:
            t.vx, t.vy = math.cos(t.heading) * cruise, math.sin(t.heading) * cruise
        t.x += t.vx * dt
        t.y += t.vy * dt + math.sin(now * 2.2 + t.phase) * 8 * dt
        t.x = float(np.clip(t.x, -60, self.w + 60))
        t.y = float(np.clip(t.y, 20 + t.radius() * 0.5, self.floor - t.radius() * 0.6))
        if t.vx > 25:
            t.facing = 1
        elif t.vx < -25:
            t.facing = -1
        t.angle = float(np.clip(math.degrees(math.atan2(t.vy, abs(t.vx) + 1e-6)), -30, 30)) * t.facing

    # ---------- drawing
    def draw(self, frame, face_pts, now):
        if self.filter_on and self.facefx is not None and face_pts is not None:
            frame = self.facefx.apply(frame, face_pts, now)
        out = cv2.addWeighted(frame, 0.86, np.full_like(frame, (240, 236, 244)), 0.14, 0)
        # soft floor glow
        band = np.linspace(0, 1, 70, dtype=np.float32)[:, None, None] ** 2 * 0.35
        y0 = self.floor - 40
        seg = out[y0:y0 + 70].astype(np.float32)
        out[y0:y0 + 70] = np.clip(seg * (1 - band[:seg.shape[0]]) + 250 * band[:seg.shape[0]], 0, 255).astype(np.uint8)
        self._shadows(out)
        for t in self.things:
            self._draw_thing(out, t, now)
        self._draw_ink(out, now)
        for p in self.particles:
            life = 1 - (now - p[4]) / p[5]
            cv2.circle(out, (int(p[0]), int(p[1])), max(1, int(3 * life + 1)), p[6], -1, cv2.LINE_AA)
        for st in self.hands.values():
            if st.get("pen") is not None:
                q = st["pen"]
                cv2.circle(out, (int(q[0]), int(q[1])), 9, INK, 2, cv2.LINE_AA)
                cv2.circle(out, (int(q[0]), int(q[1])), 3, (255, 255, 255), -1, cv2.LINE_AA)
            elif st.get("pp") is not None:
                q = st["pp"]
                if st["pinch"]:
                    cv2.circle(out, (int(q[0]), int(q[1])), 8, (255, 255, 255), -1, cv2.LINE_AA)
                else:
                    cv2.circle(out, (int(q[0]), int(q[1])), 7, (255, 255, 255), 1, cv2.LINE_AA)
        self._draw_text(out, now)
        return out

    def _shadows(self, out):
        if not self.things:
            return
        sm = np.zeros((self.h // 4, self.w // 4), np.float32)
        for t in self.things:
            r = t.radius()
            above = max(0.0, self.floor - (t.y + r * 0.8))
            k = max(0.15, 1 - above / 600)
            cv2.ellipse(sm, (int(t.x / 4), int(self.floor / 4)), (max(1, int(r * 0.9 * k / 4)), max(1, int(r * 0.18 * k / 4))),
                        0, 0, 360, 0.55 * k, -1, cv2.LINE_AA)
        sm = cv2.GaussianBlur(sm, (0, 0), 2.5)
        big = cv2.resize(sm, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        out[:] = (out * (1 - big[..., None])).astype(np.uint8)

    def _draw_thing(self, out, t, now):
        age = now - t.born
        pop = ease_back(age / 0.45) if age < 0.45 else 1.0
        if t.kind == "flower":
            self._draw_flower(out, t, now, age)
            return
        spr = t.sprite
        if t.kind == "fish":
            spr = shapes.fish_wag(spr, now + t.phase, t.info, panic=t.held)
            if t.facing < 0:
                spr = cv2.flip(spr, 1)
        sq = t.squash * math.cos((now - t.squash_t) * 22) * math.exp(-(now - t.squash_t) * 6) if t.squash else 0.0
        hold = 1.05 if t.held else 1.0
        sx, sy = t.scale * pop * hold * (1 + sq), t.scale * pop * hold * (1 - sq)
        if t.kind == "fish":
            img = transform(spr, t.angle, sx, sy)
        else:
            key = (round(t.angle / 2) * 2, round(sx, 2), round(sy, 2))
            if t.cache is None or t.cache[0] != key:
                t.cache = (key, transform(spr, key[0], key[1], key[2]))
            img = t.cache[1]
        paste(out, img, t.x, t.y)

    def _draw_flower(self, out, t, now, age):
        grow = min(1.0, age / 0.7)
        bloom = ease_back((age - 0.5) / 0.9) if age > 0.5 else 0.0
        sway = math.sin(now * 1.3 + t.phase) * 4 * min(1.0, age)
        L = t.stem_len * (1 - (1 - grow) ** 3)
        base = np.array([t.base_x, self.floor + 6])
        a = math.radians(sway)
        tip = base + np.array([math.sin(a), -math.cos(a)]) * L
        mid = (base + tip) / 2 + np.array([math.sin(now * 0.9 + t.phase) * 10, 0])
        curve = np.array([(1 - s) ** 2 * base + 2 * (1 - s) * s * mid + s * s * tip for s in np.linspace(0, 1, 24)])
        cv2.polylines(out, [curve.astype(np.int32)], False, (40, 110, 45), 10, cv2.LINE_AA)
        cv2.polylines(out, [(curve + [-2, 0]).astype(np.int32)], False, (90, 185, 95), 4, cv2.LINE_AA)
        if grow > 0.5:
            for frac, side in ((0.35, 1), (0.6, -1)):
                p = curve[int(frac * 23)]
                leaf = transform(self.leaf, -35 * side + sway, min(1.0, (grow - 0.5) * 2) * (1 if side > 0 else -1), 1)
                paste(out, leaf, p[0] + side * self.leaf.shape[1] * 0.38, p[1] - 6)
        t.x, t.y = tip[0], tip[1]
        if bloom > 0.02:
            key = (round(sway), round(bloom * t.scale, 2))
            if t.cache is None or t.cache[0] != key:
                t.cache = (key, transform(t.sprite, key[0], bloom * t.scale, bloom * t.scale))
            off = t.info.get("head_off", np.zeros(2)) * bloom * t.scale
            paste(out, t.cache[1], tip[0] + off[0], tip[1] + off[1])
        # the head's grab point is the flower's center
        t.y = tip[1]

    def _draw_ink(self, out, now):
        strokes = [(np.array(st["stroke"], np.float32), 1.0) for st in self.hands.values() if len(st["stroke"]) > 1]
        strokes += [(pts, 1 - (now - t0) / 0.5) for pts, t0 in self.fading]
        if not strokes:
            return
        glow = np.zeros((self.h // 2, self.w // 2, 3), np.uint8)
        for pts, k in strokes:
            col = tuple(int(c * k) for c in INK)
            cv2.polylines(glow, [(pts / 2).astype(np.int32)], False, col, 7, cv2.LINE_AA)
        glow = cv2.GaussianBlur(glow, (0, 0), 4)
        out[:] = cv2.add(out, cv2.resize(glow, (self.w, self.h)))
        for pts, k in strokes:
            cv2.polylines(out, [pts.astype(np.int32)], False, tuple(int(255 * k + c * (1 - k)) for c in (200, 200, 200)),
                          3, cv2.LINE_AA)

    def _draw_text(self, out, now):
        msg, at = self.toast
        if text is not None and msg and now - at < 1.8:
            img = text.render(msg, 40, (255, 252, 246), "script", 0.8)
            if img is not None:
                paste(out, img, self.w / 2, self.h * 0.13, 1 - max(0.0, (now - at - 1.2) / 0.6))
        if text is not None and (now < self.show_help_until or self.help_on):
            lines = ["point your index finger to draw  ·  lower it to bring it to life",
                     "fish swim  ·  flowers bloom  ·  anything else bounces",
                     "pinch to grab and throw  ·  pinch with both hands to stretch",
                     "C clear  ·  Z undo  ·  P photo  ·  E filter  ·  H help  ·  Q quit"]
            fade = 1.0 if self.help_on else min(1.0, (self.show_help_until - now) / 1.5)
            for i, ln in enumerate(lines):
                img = text.render(ln, 20, (255, 252, 246), "sans", 0.7)
                if img is not None:
                    paste(out, img, 24 + img.shape[1] / 2, 30 + i * 30, fade)


# ---------------------------------------------------------------- main
def main():
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    hand_lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=download_model("hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.45, min_hand_presence_confidence=0.45, min_tracking_confidence=0.45))
    face_lm = None
    if BEAUTY_FILTER:
        face_lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=download_model("face_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO, num_faces=1))

    cam_index = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else \
        (CAMERA_INDEX if CAMERA_INDEX is not None else pick_camera())
    cap = open_camera(cam_index)
    ok, frame = cap.read()
    for _ in range(10):                        # the camera can take a moment to wake up
        if ok:
            break
        time.sleep(0.15)
        ok, frame = cap.read()
    if not ok:                                 # that camera didn't work: try the others
        cap.release()
        for i in range(5):
            if i == cam_index:
                continue
            c2 = open_camera(i)
            time.sleep(0.3)
            ok, frame = c2.read()
            if ok:
                cap, cam_index = c2, i
                print(f"Using camera {i} (press V to switch)")
                break
            c2.release()
    if not ok:
        print("Couldn't open the camera. On a Mac, allow camera access for Terminal in "
              "System Settings > Privacy & Security > Camera, then try again.")
        sys.exit(1)
    h, w = frame.shape[:2]
    app = App(w, h)
    win = "Draw"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, w, h)
    fullscreen = False
    tracker = Tracker(cap, w, h, hand_lm, face_lm, mp)
    tracker.start()
    seq, last = 0, time.time()
    while True:
        seq, item = tracker.get(seq)
        if item is None:
            if not tracker.is_alive():
                break
            continue
        frame, hres, fres, now = item
        dt = min(max(now - last, 1e-3), 0.06)
        last = now
        hands = [(hd[0].category_name, np.array([[p.x * w, p.y * h] for p in lms], np.float32))
                 for lms, hd in zip(hres.hand_landmarks, hres.handedness)]
        face_pts = None
        if fres is not None and fres.face_landmarks:
            face_pts = np.array([[p.x * w, p.y * h] for p in fres.face_landmarks[0]], np.float32)
        app.update_hands(hands, now)
        app.step(now, dt)
        out = app.draw(frame, face_pts, now)
        cv2.imshow(win, out)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("c"):
            app.things.clear()
            for st in app.hands.values():
                st["hold"] = None
        elif key == ord("z") and app.things:
            gone = app.things.pop()
            for st in app.hands.values():
                if st.get("hold") is gone:
                    st["hold"] = None
        elif key == ord("p"):
            os.makedirs(SHOTS, exist_ok=True)
            path = os.path.join(SHOTS, time.strftime("draw-%Y%m%d-%H%M%S.png"))
            cv2.imwrite(path, out)
            app.say("saved!", now)
            print("Saved", path)
        elif key == ord("e"):
            app.filter_on = not app.filter_on and app.facefx is not None
        elif key == ord("h"):
            app.help_on = not app.help_on
        elif key == ord("v"):
            for step in range(1, 5):
                nxt = (cam_index + step) % 5
                c2 = open_camera(nxt)
                if c2.read()[0]:
                    with tracker.lock:
                        old, tracker.cap = tracker.cap, c2
                    old.release()
                    cam_index = nxt
                    with open(CAMERA_FILE, "w") as f:
                        f.write(str(nxt))
                    break
                c2.release()
        elif key == ord("f"):
            fullscreen = not fullscreen
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break

    tracker.stop()
    tracker.cap.release()
    hand_lm.close()
    if face_lm:
        face_lm.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
