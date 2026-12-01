"""Make an iPhone 16 Pro Max wallpaper (1320×2868) of the daily routine in starter.json.

    python make_wallpaper.py            -> wallpaper/phase1_iphone16promax.png
The top is left clear for the lock-screen clock, the bottom for the flashlight/camera buttons.
"""
import json
import os

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1320, 2868
FONT_DIRS = ["/usr/share/fonts/opentype/inter", "/Library/Fonts", os.path.expanduser("~/Library/Fonts"),
             "/System/Library/Fonts/Supplemental"]


def font(names, size):
    for d in FONT_DIRS:
        for n in names:
            p = os.path.join(d, n)
            if os.path.exists(p):
                return ImageFont.truetype(p, size)
    for n in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(n):
            return ImageFont.truetype(n, size)
    return ImageFont.load_default()


def background():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    t = y / H
    top, mid, bot = np.array([196, 176, 236]), np.array([246, 182, 208]), np.array([255, 214, 186])
    k = np.clip(t * 2, 0, 1)[..., None]
    k2 = np.clip(t * 2 - 1, 0, 1)[..., None]
    img = np.where(t[..., None] < 0.5, top * (1 - k) + mid * k, mid * (1 - k2) + bot * k2)
    base = Image.fromarray(img.astype(np.uint8))
    # soft glowing blobs
    glow = Image.new("RGB", (W, H), (0, 0, 0))
    g = ImageDraw.Draw(glow)
    for cx, cy, r, c in [(220, 520, 420, (255, 240, 250)), (1150, 1150, 520, (210, 190, 255)),
                         (300, 2200, 560, (255, 200, 220)), (1100, 2650, 420, (255, 230, 200))]:
        g.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c)
    glow = glow.filter(ImageFilter.GaussianBlur(160))
    out = Image.blend(base, ImageChops.screen(base, glow), 0.55)
    noise = (np.random.default_rng(3).normal(0, 3, (H, W, 1))).astype(np.float32)
    arr = np.clip(np.asarray(out).astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGBA")


def main():
    st = json.load(open(os.path.join(HERE, "starter.json"), encoding="utf-8"))
    rows = []
    for it in st["items"]:
        if " · " in it:
            t, a = it.split(" · ", 1)
        else:
            t, a = "then", it
        rows.append((t.replace(" am", "").replace(" pm", " pm"), a))

    img = background()
    ink, soft, accent = (58, 40, 78), (110, 88, 128), (226, 92, 146)
    f_kicker = font(["Inter-SemiBold.otf", "Helvetica.ttc"], 34)
    f_title = font(["InterDisplay-Bold.otf", "Inter-Bold.otf"], 92)
    f_sub = font(["Inter-Medium.otf"], 38)
    f_time = font(["Inter-SemiBold.otf"], 40)
    f_act = font(["Inter-Medium.otf"], 46)
    f_note = font(["InterDisplay-MediumItalic.otf", "Inter-MediumItalic.otf"], 44)

    # frosted card
    x0, x1, y0 = 90, W - 90, 1000
    row_h = 132
    y1 = y0 + 330 + row_h * len(rows) + 60
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle([x0, y0 + 24, x1, y1 + 24], 64, fill=(90, 50, 110, 60))
    img = Image.alpha_composite(img, shadow.filter(ImageFilter.GaussianBlur(40)))
    blurred = img.filter(ImageFilter.GaussianBlur(30))
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).rounded_rectangle([x0, y0, x1, y1], 64, fill=255)
    img.paste(blurred, (0, 0), mask)
    card = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    cd = ImageDraw.Draw(card)
    cd.rounded_rectangle([x0, y0, x1, y1], 64, fill=(255, 255, 255, 105), outline=(255, 255, 255, 170), width=3)
    img = Image.alpha_composite(img, card)
    d = ImageDraw.Draw(img)

    px = x0 + 80
    d.text((px, y0 + 70), "30-DAY PERSONA", font=f_kicker, fill=accent, spacing=0)
    d.text((px, y0 + 120), "Phase 1 · Reset", font=f_title, fill=ink)
    d.text((px, y0 + 232), "Days 1–10  ·  in bed by 9, up at 5", font=f_sub, fill=soft)
    # three phase bars
    bw = (x1 - 80 - px - 2 * 18) / 3
    for k in range(3):
        bx = px + k * (bw + 18)
        d.rounded_rectangle([bx, y0 + 300, bx + bw, y0 + 312], 6,
                            fill=(226, 92, 146, 255) if k == 0 else (255, 255, 255, 150))

    y = y0 + 360
    time_col = px + 70
    act_col = px + 70 + 300
    for i, (t, a) in enumerate(rows):
        cy = y + row_h / 2
        d.ellipse([px, cy - 19, px + 38, cy + 19], outline=(255, 255, 255, 255), width=4)
        d.text((time_col, cy), t, font=f_time, fill=accent if t else soft, anchor="lm")
        # wrap long activities
        words, line, lines = a.split(), "", []
        for w_ in words:
            test = (line + " " + w_).strip()
            if d.textlength(test, font=f_act) > x1 - 70 - act_col and line:
                lines.append(line)
                line = w_
            else:
                line = test
        lines.append(line)
        start = cy - (len(lines) - 1) * 28
        for j, ln in enumerate(lines):
            d.text((act_col if t else time_col, start + j * 56), ln, font=f_act, fill=ink, anchor="lm")
        if i < len(rows) - 1:
            d.line([time_col, y + row_h, x1 - 70, y + row_h], fill=(255, 255, 255, 130), width=2)
        y += row_h

    d.text((W / 2, y1 + 120), "become her.", font=f_note, fill=(150, 90, 140, 255), anchor="mm")
    out_dir = os.path.join(HERE, "wallpaper")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "phase1_iphone16promax.png")
    img.convert("RGB").save(path, optimize=True)
    print("Saved", path)


if __name__ == "__main__":
    main()
