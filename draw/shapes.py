"""Turn a finger-drawn line into a puffy 3D-looking sprite, and guess what it is (fish, flower, blob, noodle)."""
import math

import cv2
import numpy as np

LIGHT = np.array([-0.45, -0.65, 0.62], np.float32)
LIGHT /= np.linalg.norm(LIGHT)
HALF = LIGHT + np.array([0, 0, 1], np.float32)
HALF /= np.linalg.norm(HALF)

FISH_COLORS = [((40, 150, 255), (90, 210, 255)),     # goldfish orange -> yellow (BGR)
               ((90, 110, 255), (170, 170, 255)),    # coral -> pink
               ((200, 170, 40), (240, 230, 140)),    # teal -> aqua
               ((220, 120, 160), (250, 200, 230)),   # lavender
               ((70, 200, 250), (180, 240, 255))]    # sunny yellow
PETAL_COLORS = [((170, 120, 255), (225, 205, 255)),  # pink
                ((235, 150, 200), (250, 215, 240)),  # lilac
                ((90, 200, 255), (200, 245, 255)),   # buttercup
                ((120, 120, 245), (200, 200, 255)),  # poppy red
                ((250, 250, 250), (255, 240, 250))]  # white daisy
BLOB_COLORS = [(190, 150, 255), (160, 220, 140), (250, 200, 120), (120, 200, 255), (230, 160, 210), (140, 140, 250)]


# ---------------------------------------------------------------- stroke geometry
def resample(pts, n):
    pts = np.asarray(pts, np.float32)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    d = np.concatenate([[0], np.cumsum(seg)])
    if d[-1] < 1e-3:
        return np.repeat(pts[:1], n, 0)
    t = np.linspace(0, d[-1], n)
    return np.stack([np.interp(t, d, pts[:, 0]), np.interp(t, d, pts[:, 1])], 1).astype(np.float32)


def length(pts):
    return float(np.linalg.norm(np.diff(np.asarray(pts, np.float32), axis=0), axis=1).sum())


def _crossings(poly):
    n, count = len(poly), 0
    for i in range(n - 1):
        p, r = poly[i], poly[i + 1] - poly[i]
        for j in range(i + 2, n - 1):
            if i == 0 and j == n - 2:
                continue
            q, s = poly[j], poly[j + 1] - poly[j]
            den = r[0] * s[1] - r[1] * s[0]
            if abs(den) < 1e-9:
                continue
            t = ((q[0] - p[0]) * s[1] - (q[1] - p[1]) * s[0]) / den
            u = ((q[0] - p[0]) * r[1] - (q[1] - p[1]) * r[0]) / den
            if 0 < t < 1 and 0 < u < 1:
                count += 1
    return count


def classify(pts):
    """'fish', 'flower', 'blob' (closed shapes) or 'noodle' (open line)."""
    pts = np.asarray(pts, np.float32)
    lo, hi = pts.min(0), pts.max(0)
    diag = float(np.linalg.norm(hi - lo))
    closed = np.linalg.norm(pts[0] - pts[-1]) < max(45.0, 0.28 * diag)
    if not closed or diag < 50:
        return "noodle"
    poly = resample(np.vstack([pts, pts[:1]]), 160)
    area = abs(cv2.contourArea(poly))
    if area < 0.04 * diag * diag:
        return "noodle"
    c = poly.mean(0)
    r = np.linalg.norm(poly - c, axis=1)
    k = np.ones(7, np.float32) / 7
    rs = np.convolve(np.concatenate([r[-3:], r, r[:3]]), k, "same")[3:-3]
    mean = r.mean()
    lobes = 0
    n = len(rs)
    for i in range(n):
        win = [rs[(i + d) % n] for d in range(-6, 7)]
        if rs[i] < max(win):
            continue
        around = [rs[(i + d) % n] for d in range(-14, 15)]
        if rs[i] - min(around) > 0.16 * mean:
            lobes += 1
    ev = np.sort(np.linalg.eigvalsh(np.cov((poly - c).T)))
    elong = math.sqrt(max(ev[1], 1e-6) / max(ev[0], 1e-6))
    crosses = _crossings(resample(pts, 90))
    if lobes >= 4 and elong < 1.7:
        return "flower"
    if elong >= 1.5 or crosses >= 1:
        return "fish"
    return "blob"


# ---------------------------------------------------------------- 3D look
def inflate(mask, color, outline=None, outline_color=None, puff=0.9):
    """mask: uint8 0/255. color: (H,W,3) float BGR image or a BGR tuple. Returns BGRA uint8."""
    H, W = mask.shape
    if not isinstance(color, np.ndarray):
        color = _solid(H, W, color)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    m = max(float(dist.max()), 1.0)
    d = dist / m
    h = np.sqrt(np.clip(1 - (1 - d) ** 2, 0, 1)) * m * puff
    h = cv2.GaussianBlur(h, (0, 0), max(1.5, m * 0.06))
    gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3) / 8
    inv = 1 / np.sqrt(gx * gx + gy * gy + 1)
    nx, ny, nz = -gx * inv, -gy * inv, inv
    diff = np.clip(nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2], 0, 1)
    spec = np.clip(nx * HALF[0] + ny * HALF[1] + nz * HALF[2], 0, 1) ** 70
    occl = 0.72 + 0.28 * np.sqrt(d)
    rgb = color * ((0.32 + 0.8 * diff) * occl)[..., None] + (255 * 0.75 * spec)[..., None]
    rim = np.clip(1 - nz, 0, 1) ** 2 * 0.18                 # a little glow around the rim
    rgb += color * rim[..., None]
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    if outline is not None and len(outline) > 1:
        oc = outline_color if outline_color is not None else (40, 40, 60)
        cv2.polylines(rgb, [np.round(outline).astype(np.int32)], False, oc, 3, cv2.LINE_AA)
    alpha = cv2.GaussianBlur(mask, (0, 0), 0.8)
    return np.dstack([rgb, alpha])


def _gradient(H, W, a, b, axis=1):
    t = np.linspace(0, 1, W if axis == 1 else H, dtype=np.float32)
    g = np.array(a, np.float32)[None] * (1 - t[:, None]) + np.array(b, np.float32)[None] * t[:, None]
    img = np.empty((H, W, 3), np.float32)
    if axis == 1:
        img[:] = g[None]
    else:
        img[:] = g[:, None]
    return img


def _solid(H, W, c):
    img = np.empty((H, W, 3), np.float32)
    img[:] = c
    return img


def _mask_from(pts, pad, closed=True, thick=None):
    lo = pts.min(0) - pad
    p = pts - lo
    W, H = int(math.ceil(p[:, 0].max() + pad)), int(math.ceil(p[:, 1].max() + pad))
    mask = np.zeros((H, W), np.uint8)
    if closed:
        ip = np.round(p).astype(np.int32)
        cv2.fillPoly(mask, [ip], 255, cv2.LINE_8)
        cv2.polylines(mask, [ip], True, 255, 3, cv2.LINE_8)
        # fill every enclosed part (a line that crosses itself would otherwise leave holes)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        mask[:] = 0
        cv2.drawContours(mask, cnts, -1, 255, -1)
    else:
        cv2.polylines(mask, [np.round(p).astype(np.int32)], False, 255, thick, cv2.LINE_AA)
        mask = np.where(mask > 127, 255, 0).astype(np.uint8)
    return mask, p, lo


def _limit(pts, max_size=460):
    lo, hi = pts.min(0), pts.max(0)
    s = max_size / max(float((hi - lo).max()), 1)
    if s < 1:
        c = (lo + hi) / 2
        pts = c + (pts - c) * s
    return pts


# ---------------------------------------------------------------- builders
def build(kind, pts, rng):
    """Returns dict with the sprite and what the animation needs. Sprite center = object position."""
    pts = _limit(resample(pts, max(24, int(length(pts) / 4))))
    if kind == "fish":
        return _fish(pts, rng)
    if kind == "flower":
        return _flower(pts, rng)
    if kind == "blob":
        mask, p, lo = _mask_from(pts, 10)
        col = BLOB_COLORS[rng.integers(len(BLOB_COLORS))]
        H, W = mask.shape
        spr = inflate(mask, _gradient(H, W, col, tuple(min(255, c + 50) for c in col), axis=0),
                      np.vstack([p, p[:1]]), tuple(int(c * 0.5) for c in col))
        return {"sprite": spr, "center": lo + np.array([W, H]) / 2, "radius": _radius(mask)}
    # noodle: an open line becomes a squishy tube
    thick = int(np.clip(length(pts) / 18, 18, 34))
    mask, p, lo = _mask_from(pts, thick, closed=False, thick=thick)
    col = BLOB_COLORS[rng.integers(len(BLOB_COLORS))]
    H, W = mask.shape
    spr = inflate(mask, _gradient(H, W, col, tuple(min(255, c + 60) for c in col)), puff=1.0)
    return {"sprite": spr, "center": lo + np.array([W, H]) / 2, "radius": _radius(mask)}


def _radius(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 20.0
    c = np.array([xs.mean(), ys.mean()])
    d = np.sqrt((xs - c[0]) ** 2 + (ys - c[1]) ** 2)
    return float(np.percentile(d, 85)) + 4


def _fish(pts, rng):
    c = pts.mean(0)
    ev, vec = np.linalg.eigh(np.cov((pts - c).T))
    ax = vec[:, 1]
    ang = math.atan2(ax[1], ax[0])
    R = np.array([[math.cos(-ang), -math.sin(-ang)], [math.sin(-ang), math.cos(-ang)]], np.float32)
    q = (pts - c) @ R.T
    # which end is the tail? the end past the narrowest "waist" (or the thinner end)
    mask, p, lo = _mask_from(q, 4)
    widths = (mask > 0).sum(0).astype(np.float32)
    widths = np.convolve(widths, np.ones(5) / 5, "same")
    W = len(widths)
    mx = widths.max() + 1e-6
    li = slice(int(W * 0.1), int(W * 0.45))
    ri = slice(int(W * 0.55), int(W * 0.9))
    wl = widths[li].min() / mx if widths[li].size else 1
    wr = widths[ri].min() / mx if widths[ri].size else 1
    if min(wl, wr) < 0.6 and abs(wl - wr) > 0.05:
        tail_left = wl < wr
    else:
        tail_left = widths[: max(1, W // 8)].mean() < widths[-max(1, W // 8):].mean()
    if not tail_left:
        q[:, 0] = -q[:, 0]                      # mirror so the head points to +x
    wag = 0.1
    span_y = float(q[:, 1].max() - q[:, 1].min())
    pad = int(10 + span_y * wag)
    mask, p, lo = _mask_from(q, pad)
    H, W = mask.shape
    a, b = FISH_COLORS[rng.integers(len(FISH_COLORS))]
    spr = inflate(mask, _gradient(H, W, a, b), np.vstack([p, p[:1]]), tuple(int(v * 0.45) for v in a))
    # eye near the head
    cols = np.nonzero(mask.any(0))[0]
    x0, x1 = cols.min(), cols.max()
    ex = int(x0 + (x1 - x0) * 0.8)
    rows = np.nonzero(mask[:, ex])[0]
    if len(rows):
        top, bot = rows.min(), rows.max()
        ey = int(top + (bot - top) * 0.38)
        er = max(5, int((bot - top) * 0.1))
        cv2.circle(spr, (ex, ey), er, (255, 255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(spr, (ex + er // 3, ey), max(2, int(er * 0.55)), (30, 25, 25, 255), -1, cv2.LINE_AA)
        cv2.circle(spr, (ex + er // 3 + 1, ey - er // 3), max(1, er // 4), (255, 255, 255, 255), -1, cv2.LINE_AA)
        # tiny smile
        mx_ = int(x0 + (x1 - x0) * 0.93)
        my_ = int(top + (bot - top) * 0.62)
        cv2.ellipse(spr, (mx_, my_), (max(2, er // 2), max(1, er // 3)), 0, 200, 340, (40, 40, 80, 255), 2, cv2.LINE_AA)
    return {"sprite": spr, "center": c, "radius": _radius(mask), "length": float(x1 - x0), "x0": int(x0),
            "wag_px": span_y * wag, "facing": 1}


def _flower(pts, rng):
    mask, p, lo = _mask_from(pts, 10)
    H, W = mask.shape
    a, b = PETAL_COLORS[rng.integers(len(PETAL_COLORS))]
    c = p.mean(0)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rr = np.sqrt((xx - c[0]) ** 2 + (yy - c[1]) ** 2)
    t = np.clip(rr / (rr[mask > 0].max() + 1e-6), 0, 1)[..., None]
    col = np.array(b, np.float32) * (1 - t) + np.array(a, np.float32) * t
    spr = inflate(mask, col, np.vstack([p, p[:1]]), tuple(int(v * 0.55) for v in a), puff=0.6)
    # a round, glossy center
    r = max(8, int(np.linalg.norm(p - c, axis=1).mean() * 0.24))
    cm = np.zeros((r * 2 + 8, r * 2 + 8), np.uint8)
    cv2.circle(cm, (r + 4, r + 4), r, 255, -1, cv2.LINE_AA)
    center = inflate(np.where(cm > 127, 255, 0).astype(np.uint8), _gradient(*cm.shape, (40, 190, 250), (60, 150, 230), axis=0))
    # little dots on the center like pollen
    for _ in range(8):
        ang, d = rng.uniform(0, 6.28), rng.uniform(0, r * 0.6)
        cv2.circle(center, (int(r + 4 + math.cos(ang) * d), int(r + 4 + math.sin(ang) * d)), 1, (30, 110, 180, 255), -1)
    _over(spr, center, int(c[0]), int(c[1]))
    return {"sprite": spr, "center": lo + np.array([W, H]) / 2, "radius": _radius(mask),
            "head_off": np.array([W / 2 - c[0], H / 2 - c[1]])}


def _over(dst, src, cx, cy):
    h, w = src.shape[:2]
    x0, y0 = cx - w // 2, cy - h // 2
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(dst.shape[1], x0 + w), min(dst.shape[0], y0 + h)
    if X1 <= X0 or Y1 <= Y0:
        return
    s = src[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0].astype(np.float32)
    d = dst[Y0:Y1, X0:X1].astype(np.float32)
    a = s[..., 3:4] / 255
    d[..., :3] = s[..., :3] * a + d[..., :3] * (1 - a)
    d[..., 3:4] = np.maximum(d[..., 3:4], s[..., 3:4])
    dst[Y0:Y1, X0:X1] = d.astype(np.uint8)


def leaf_sprite(size=46):
    m = np.zeros((size, int(size * 2.1)), np.uint8)
    cv2.ellipse(m, (m.shape[1] // 2, size // 2), (int(size * 0.95), int(size * 0.36)), 0, 0, 360, 255, -1, cv2.LINE_AA)
    m = np.where(m > 127, 255, 0).astype(np.uint8)
    spr = inflate(m, _gradient(*m.shape, (60, 150, 60), (110, 210, 120)), puff=0.5)
    cv2.line(spr, (8, size // 2), (m.shape[1] - 8, size // 2), (50, 120, 50, 255), 1, cv2.LINE_AA)
    return spr


def fish_wag(spr, t, info, panic=False):
    """Swish the tail: rows shift up/down more toward the tail (left side of the sprite)."""
    H, W = spr.shape[:2]
    L = max(info["length"], 1)
    amp = info["wag_px"] * (1.6 if panic else 1.0)
    speed = 14 if panic else 7
    xs = np.arange(W, dtype=np.float32)
    tail = np.clip(1 - (xs - info["x0"]) / L, 0, 1) ** 2
    dy = amp * np.sin(t * speed - xs / L * 3.2) * tail
    map_x = np.repeat(xs[None], H, 0)
    map_y = np.arange(H, dtype=np.float32)[:, None] - dy[None]
    return cv2.remap(spr, map_x, map_y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
