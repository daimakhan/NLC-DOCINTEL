r"""
make_images.py : builds the voucher image dataset (original + edited copies).

Run (Windows):
    py -m pip install pillow numpy
    py make_images.py --real sroie\data --out dataset --total 2500

What it does
  1. Reads the real receipts (SROIE) and removes exact duplicate files.
  2. Generates synthetic vouchers until it has --total original images.
  3. Makes ONE edited copy of every original (amount / date / name retyped,
     part erased, or part copy-pasted) and saves a mask of the changed area.
  4. Writes labels.csv (label, edit %, train/val/test split by source image).
Result: about 2 x --total images (2500 -> about 5000 files).
"""
import argparse, csv, hashlib, random
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

MONO = [r"C:\Windows\Fonts\cour.ttf", r"C:\Windows\Fonts\consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "DejaVuSansMono.ttf"]
SANS = [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"]

SHOPS = ["GREEN VALLEY MART", "CITY BAZAAR", "AL-NOOR STORE", "BRIGHT STATIONERS", "METRO GROCERS",
         "FRESH BITES CAFE", "TECHZONE ELECTRONICS", "SUNRISE PHARMACY", "KHAN TRADERS", "PRIME HARDWARE",
         "DAILY NEEDS SUPERSTORE", "ROYAL BOOK DEPOT", "LAHORE SWEETS", "BLUE MOON BAKERY"]
STREETS = ["Main Boulevard, Lahore", "Jinnah Road, Karachi", "Mall Road, Rawalpindi", "University Road, Peshawar",
           "Blue Area, Islamabad", "Satellite Town, Multan", "Civil Lines, Faisalabad"]
ITEMS = ["Rice 5kg", "Cooking Oil 1L", "Sugar 2kg", "Tea Pack", "Notebook A4", "Ball Pen Set", "USB Cable",
         "Milk 1L", "Bread Large", "Detergent 1kg", "Biscuits", "Shampoo", "Batteries AA", "Printer Paper",
         "Mineral Water", "Flour 10kg", "Lentils 1kg", "Juice Box", "Soap Bar", "Cleaning Spray"]
PEOPLE = ["Ali Khan", "Sara Ahmed", "Usman Tariq", "Ayesha Malik", "Bilal Hussain", "Hina Raza",
          "Imran Shah", "Zainab Fatima", "Hamza Iqbal", "Noor Saeed"]
PAPERS = [(255, 255, 255), (250, 248, 240), (244, 244, 244), (252, 250, 245)]
INKS = [(15, 15, 15), (30, 30, 30), (20, 25, 40)]


def get_font(cands, size):
    for p in cands:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def rand_date(rng):
    return f"{rng.randint(1,28):02d}/{rng.randint(1,12):02d}/{rng.randint(2018,2026)}"


def rand_amount(rng):
    return f"{rng.randint(1,999)}.{rng.randint(0,99):02d}"


# ---------------------------------------------------------------- synthetic voucher
def make_voucher(rng):
    W = rng.choice([560, 600, 640]); fs = rng.choice([20, 22, 24])
    cands = MONO if rng.random() < 0.6 else SANS
    font, big = get_font(cands, fs), get_font(cands, fs + 8)
    paper, ink = rng.choice(PAPERS), rng.choice(INKS)
    img = Image.new("RGB", (W, 1500), paper)
    d = ImageDraw.Draw(img)
    fields = {}

    def put(text, x, y, f, anchor="l"):
        w = d.textlength(text, font=f)
        if anchor == "r": x -= w
        elif anchor == "c": x -= w / 2
        bb = d.textbbox((x, y), text, font=f)
        d.text((x, y), text, font=f, fill=ink)
        return tuple(int(v) for v in bb)

    def rule(y):
        d.line([(28, y), (W - 28, y)], fill=ink, width=1)

    y = 28
    put(rng.choice(SHOPS), W / 2, y, big, "c"); y += fs + 22
    put(rng.choice(STREETS), W / 2, y, font, "c"); y += fs + 16
    rule(y); y += 14
    lab = "Voucher No: "; put(lab, 30, y, font)
    fields["voucher_no"] = put(f"{rng.randint(100000,999999)}", 30 + d.textlength(lab, font=font), y, font); y += fs + 10
    lab = "Date: "; put(lab, 30, y, font)
    fields["date"] = put(rand_date(rng), 30 + d.textlength(lab, font=font), y, font); y += fs + 10
    lab = "Customer: "; put(lab, 30, y, font)
    fields["customer"] = put(rng.choice(PEOPLE), 30 + d.textlength(lab, font=font), y, font); y += fs + 14
    rule(y); y += 12
    put("Item", 30, y, font); put("Qty", W - 170, y, font, "r"); put("Amount", W - 30, y, font, "r"); y += fs + 10
    rule(y); y += 12
    sub = 0.0
    for it in rng.sample(ITEMS, rng.randint(3, 9)):
        q, p = rng.randint(1, 5), rng.randint(40, 4000) / 10
        sub += q * p
        put(it, 30, y, font); put(str(q), W - 170, y, font, "r"); put(f"{q*p:.2f}", W - 30, y, font, "r")
        y += fs + 8
    y += 4; rule(y); y += 12
    tax = sub * 0.06
    put("Subtotal", 30, y, font); put(f"{sub:.2f}", W - 30, y, font, "r"); y += fs + 8
    put("Tax 6%", 30, y, font); put(f"{tax:.2f}", W - 30, y, font, "r"); y += fs + 12
    put("TOTAL", 30, y, big)
    fields["total"] = put(f"{sub+tax:.2f}", W - 30, y, big, "r"); y += fs + 20
    rule(y); y += 12
    put("Paid by: " + rng.choice(["CASH", "CARD", "ONLINE"]), 30, y, font); y += fs + 16
    put("Thank you, visit again!", W / 2, y, font, "c"); y += fs + 30
    img = img.crop((0, 0, W, y))
    # scan-like noise and slight blur (same for every voucher)
    arr = np.asarray(img).astype(np.float32)
    arr += np_rng(rng).normal(0, rng.uniform(3, 7), arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.6)))
    return img, fields, {"cands": cands, "fs": fs}


def np_rng(rng):
    return np.random.default_rng(rng.randint(0, 2**31 - 1))


# ---------------------------------------------------------------- edit helpers
def clamp(box, size):
    W, H = size
    x0, y0, x1, y1 = box
    return max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))


def bg_color(arr, box, ring=6):
    x0, y0, x1, y1 = box
    H, W, _ = arr.shape
    xa, ya, xb, yb = max(0, x0 - ring), max(0, y0 - ring), min(W, x1 + ring), min(H, y1 + ring)
    region = arr[ya:yb, xa:xb]
    m = np.ones(region.shape[:2], bool)
    m[y0 - ya:y1 - ya, x0 - xa:x1 - xa] = False
    px = region[m]
    return tuple(int(v) for v in np.median(px, axis=0)) if len(px) else (255, 255, 255)


def ink_color(arr, box):
    x0, y0, x1, y1 = box
    px = arr[y0:y1, x0:x1].reshape(-1, 3)
    if len(px) == 0: return (30, 30, 30)
    lum = px.sum(axis=1)
    dark = px[lum <= np.percentile(lum, 10)]
    return tuple(int(v) for v in dark.mean(axis=0))


def retype(img, box, text, rng, cands, fs=None, align="left"):
    """Cover the old text with background colour and write new text."""
    img = img.copy()
    box = clamp(box, img.size)
    arr = np.asarray(img)
    x0, y0, x1, y1 = box
    bg, ink = bg_color(arr, box), ink_color(arr, box)
    d = ImageDraw.Draw(img)
    pad = 2
    d.rectangle([x0 - pad, y0 - pad, x1 + pad, y1 + pad], fill=bg)
    size = fs or max(10, int((y1 - y0) * 0.9))
    font = get_font(cands, size)
    bb = d.textbbox((0, 0), text, font=font)
    tw = bb[2] - bb[0]
    tx = (x1 - tw) if align == "right" else x0
    d.text((tx - bb[0], y0 - bb[1]), text, font=font, fill=ink)
    nb = (tx, y0, tx + tw, y0 + (bb[3] - bb[1]))
    out = (min(x0 - pad, nb[0]), min(y0 - pad, nb[1]), max(x1 + pad, nb[2]), max(y1 + pad, nb[3]))
    return img, clamp(out, img.size)


def copy_move(img, rng):
    img = img.copy(); W, H = img.size
    pw = max(10, int(W * rng.uniform(0.15, 0.35))); ph = max(12, int(H * rng.uniform(0.02, 0.05)))
    pw, ph = min(pw, W - 2), min(ph, H - 2)
    sx, sy = rng.randint(0, W - pw), rng.randint(0, H - ph)
    dx, dy = sx, sy
    for _ in range(30):
        dx, dy = rng.randint(0, W - pw), rng.randint(0, H - ph)
        if abs(dy - sy) > ph: break
    img.paste(img.crop((sx, sy, sx + pw, sy + ph)), (dx, dy))
    return img, (dx, dy, dx + pw, dy + ph)


def erase(img, rng):
    img = img.copy(); W, H = img.size
    w, h = int(W * rng.uniform(0.15, 0.4)), max(12, int(H * rng.uniform(0.015, 0.03)))
    x0 = rng.randint(int(W * 0.05), max(int(W * 0.05) + 1, W - w - 1))
    y0 = rng.randint(int(H * 0.25), max(int(H * 0.25) + 1, int(H * 0.85) - h))
    box = clamp((x0, y0, x0 + w, y0 + h), img.size)
    bg = bg_color(np.asarray(img), box)
    ImageDraw.Draw(img).rectangle(box, fill=bg)
    return img, box


def edit_synthetic(img, fields, meta, rng):
    kind = rng.choices(["amount", "date", "voucher_no", "customer", "copy_move"], [45, 20, 10, 15, 10])[0]
    cands = meta["cands"] if rng.random() < 0.6 else (SANS if meta["cands"] is MONO else MONO)  # sometimes a different font
    if kind == "amount":
        return kind, *retype(img, fields["total"], rand_amount(rng), rng, cands, fs=meta["fs"] + 8, align="right")
    if kind == "date":
        return kind, *retype(img, fields["date"], rand_date(rng), rng, cands, fs=meta["fs"])
    if kind == "voucher_no":
        return kind, *retype(img, fields["voucher_no"], str(rng.randint(100000, 999999)), rng, cands, fs=meta["fs"])
    if kind == "customer":
        return kind, *retype(img, fields["customer"], rng.choice(PEOPLE), rng, cands, fs=meta["fs"])
    return (kind, *copy_move(img, rng))


def edit_real(img, rng):
    W, H = img.size
    kind = rng.choices(["retype", "copy_move", "erase"], [50, 30, 20])[0]
    if kind == "retype":
        h = max(16, int(H * 0.018)); w = int(W * rng.uniform(0.1, 0.22))
        x0 = rng.randint(int(W * 0.15), int(W * 0.65)); y0 = rng.randint(int(H * 0.25), int(H * 0.85) - h)
        cands = rng.choice([MONO, SANS])
        im, box = retype(img, (x0, y0, x0 + w, y0 + h), rand_amount(rng), rng, cands)
        return kind, im, box
    if kind == "copy_move":
        return (kind, *copy_move(img, rng))
    return (kind, *erase(img, rng))


# ---------------------------------------------------------------- saving
def save_img(img, path, fmt, rng, resave=False):
    if fmt == "png":
        img.save(path); return
    img.save(path, quality=rng.randint(82, 95))
    if resave:  # some originals were also saved twice, so "saved twice" is not a giveaway
        Image.open(path).convert("RGB").save(path, quality=rng.randint(78, 95))


def find_images(folders):
    files = []
    for f in folders:
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
            files += list(Path(f).rglob(ext))
    return sorted(set(files))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", nargs="*", default=[], help="folders with real receipt images")
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--total", type=int, default=2500, help="number of ORIGINAL images (edited copies are added on top)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-side", type=int, default=1600, help="shrink real images larger than this")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out)
    for sub in ("images/original", "images/edited", "masks"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # 1. real images, duplicates removed by file hash
    seen, real = set(), []
    for p in find_images(a.real):
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if h in seen: continue
        seen.add(h); real.append((p, h[:8]))
    dup = len(find_images(a.real)) - len(real)
    print(f"Real images: {len(real)} unique ({dup} duplicates removed)")
    real = real[:a.total]
    n_syn = max(0, a.total - len(real))
    print(f"Synthetic vouchers to generate: {n_syn}")

    jobs = [("sroie", f"real_{h}", p) for p, h in real] + [("synthetic", f"syn_{i:05d}", None) for i in range(n_syn)]
    rng.shuffle(jobs)
    n = len(jobs)
    split_of = {}
    for i, (_, sid, _) in enumerate(jobs):  # split by SOURCE image, so an original and its edit never get separated
        split_of[sid] = "train" if i < 0.70 * n else ("val" if i < 0.85 * n else "test")

    rows = []
    for k, (source, sid, path) in enumerate(jobs, 1):
        fields = meta = None
        if source == "sroie":
            base = Image.open(path).convert("RGB")
            if max(base.size) > a.max_side:
                s = a.max_side / max(base.size)
                base = base.resize((int(base.width * s), int(base.height * s)), Image.LANCZOS)
        else:
            base, fields, meta = make_voucher(rng)
        fmt = "png" if rng.random() < 0.2 else "jpg"
        o_rel, e_rel, m_rel = f"images/original/{sid}.{fmt}", f"images/edited/{sid}_edit.{fmt}", f"masks/{sid}_edit.png"
        save_img(base, out / o_rel, fmt, rng, resave=rng.random() < 0.5)
        cur = Image.open(out / o_rel).convert("RGB")           # edit what is really on disk
        if source == "sroie":
            etype, edited, box = edit_real(cur, rng)
        else:
            etype, edited, box = edit_synthetic(cur, fields, meta, rng)
        save_img(edited, out / e_rel, fmt, rng)
        W, H = cur.size
        mask = Image.new("L", (W, H), 0); ImageDraw.Draw(mask).rectangle(box, fill=255); mask.save(out / m_rel)
        pct = round(100 * (box[2] - box[0]) * (box[3] - box[1]) / (W * H), 3)
        rows.append([o_rel, "original", sid, source, split_of[sid], "", 0, "", "", W, H])
        rows.append([e_rel, "edited", sid, source, split_of[sid], etype, pct, m_rel, " ".join(map(str, box)), W, H])
        if k % 100 == 0 or k == n: print(f"  {k}/{n} sources done")

    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "label", "source_id", "source", "split", "edit_type", "edit_percent", "mask_file", "bbox_x0_y0_x1_y1", "width", "height"])
        w.writerows(rows)
    print(f"\nDone. {len(rows)} images written to '{out}' (originals: {len(rows)//2}, edited: {len(rows)//2}).")
    print("List of labels:", out / "labels.csv")


if __name__ == "__main__":
    main()
