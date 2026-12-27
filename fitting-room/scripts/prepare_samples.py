"""Prepare studio looks and product shots for the fitting-room demo."""

from __future__ import annotations

import urllib.request
from pathlib import Path

from PIL import Image

SEARCH = [
    Path(r"C:\Users\Docker\AppData\Local\Temp\fashion-hunt\pretty"),
    Path(r"C:\Users\Docker\AppData\Local\Temp\pexels-products"),
    Path(r"C:\Users\Docker\AppData\Local\Temp\pexels-candidates"),
]
CACHE = SEARCH[1]
OUT = Path(__file__).resolve().parents[1] / "samples"
OUT.mkdir(parents=True, exist_ok=True)
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    "Referer": "https://www.pexels.com/",
}

LOOK_CROPS = {
    "look-casual.jpg": (0.38, 0.06, 0.98, 0.98),
}

LOOKS = {
    "person.jpg": 7143497,
    "look-cream.jpg": 7143497,
    "look-white-blazer.jpg": 3888210,
    "look-beige.jpg": 18173600,
    "look-beige-set.jpg": 31450892,
    "look-work.jpg": 26728093,
    "look-trousers.jpg": 10532718,
    "look-shirt-jeans.jpg": 17630808,
    "look-casual.jpg": 17745134,
    "look-camel.jpg": 33724870,
    "look-coat.jpg": 19002434,
    "look-dress.jpg": 20335937,
    "look-evening.jpg": 13364869,
}

# (source, crop box as fractions left, top, right, bottom)
# source is a Pexels photo id, or a (filename, url) pair for other free stock.
GARMENTS = {
    "top-white-shirt.jpg": (28576622, (0.00, 0.14, 0.50, 1.00)),
    "top-white-tee.jpg": (8148576, (0.16, 0.30, 0.88, 0.80)),
    "bottom-blue-jeans.jpg": (39457759, (0.10, 0.06, 0.90, 0.78)),
    "bottom-light-jeans.jpg": (39457820, (0.08, 0.10, 0.92, 0.82)),
    "bottom-black-trousers.jpg": (
        ("needpix-trousers.jpg", "https://storage.needpix.com/rsynced_images/trousers-2685231_1280.jpg"),
        (0.28, 0.04, 0.72, 0.96),
    ),
    "outer-black-blazer.jpg": (6764954, (0.22, 0.16, 0.78, 0.62)),
    "outer-beige-blazer.jpg": (14577586, (0.00, 0.00, 0.48, 0.62)),
    "outer-white-blazer.jpg": (3888210, (0.30, 0.24, 0.70, 0.58)),
    "outer-cream-jacket.jpg": (7143497, (0.28, 0.18, 0.74, 0.50)),
    "outer-black-coat.jpg": (19002434, (0.28, 0.16, 0.78, 0.62)),
    "outer-camel-coat.jpg": (33724870, (0.22, 0.16, 0.78, 0.58)),
    "dress-floral.jpg": (20335937, (0.28, 0.24, 0.74, 0.78)),
    "dress-gold.jpg": (13364869, (0.34, 0.16, 0.68, 0.82)),
    "dress-beige-set.jpg": (31450892, (0.34, 0.24, 0.66, 0.78)),
    "shoes-white.jpg": (1461048, (0.04, 0.06, 0.96, 0.94)),
    "shoes-black-boots.jpg": (27256450, (0.06, 0.04, 0.94, 0.96)),
}


def download(url: str, dest: Path, referer: str) -> Path:
    headers = dict(HEADERS)
    headers["Referer"] = referer
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=40) as response:
        dest.write_bytes(response.read())
    return dest


def find_source(source: int | tuple[str, str]) -> Path:
    if isinstance(source, tuple):
        name, url = source
        for folder in SEARCH:
            path = folder / name
            if path.exists() and path.stat().st_size > 5000:
                return path
        CACHE.mkdir(parents=True, exist_ok=True)
        return download(url, CACHE / name, "https://www.needpix.com/")

    name = f"{source}.jpg"
    for folder in SEARCH:
        path = folder / name
        if path.exists() and path.stat().st_size > 5000:
            return path
    CACHE.mkdir(parents=True, exist_ok=True)
    url = f"https://images.pexels.com/photos/{source}/pexels-photo-{source}.jpeg?auto=compress&cs=tinysrgb&w=1600"
    return download(url, CACHE / name, "https://www.pexels.com/")


def save_resized(img: Image.Image, dest: Path, max_side: int = 1100) -> None:
    img = img.convert("RGB")
    scale = min(1.0, max_side / max(img.size))
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS)
    img.save(dest, quality=88, optimize=True)


def crop_frac(img: Image.Image, box: tuple[float, float, float, float]) -> Image.Image:
    w, h = img.size
    left, top, right, bottom = box
    return img.crop((int(w * left), int(h * top), int(w * right), int(h * bottom)))


def cutout_dark_background(img: Image.Image, tolerance: int = 42) -> Image.Image:
    rgba = img.convert("RGBA")
    pixels = rgba.load()
    width, height = rgba.size
    corners = [
        pixels[2, 2][:3],
        pixels[width - 3, 2][:3],
        pixels[2, height - 3][:3],
        pixels[width - 3, height - 3][:3],
    ]
    bg = tuple(sum(channel[i] for channel in corners) / 4 for i in range(3))
    visited = set()
    stack = []

    def close(color: tuple[int, int, int]) -> bool:
        return sum((color[i] - bg[i]) ** 2 for i in range(3)) ** 0.5 <= tolerance

    def push(x: int, y: int) -> None:
        if x < 0 or y < 0 or x >= width or y >= height or (x, y) in visited:
            return
        if close(pixels[x, y][:3]):
            visited.add((x, y))
            stack.append((x, y))

    for x in range(width):
        push(x, 0)
        push(x, height - 1)
    for y in range(height):
        push(0, y)
        push(width - 1, y)
    while stack:
        x, y = stack.pop()
        r, g, b, _ = pixels[x, y]
        pixels[x, y] = (r, g, b, 0)
        push(x + 1, y)
        push(x - 1, y)
        push(x, y + 1)
        push(x, y - 1)

    bbox = rgba.getbbox()
    return rgba.crop(bbox) if bbox else rgba


def main() -> None:
    for old in OUT.glob("*"):
        if old.is_file():
            old.unlink()

    for name, photo_id in LOOKS.items():
        img = Image.open(find_source(photo_id))
        if name in LOOK_CROPS:
            img = crop_frac(img, LOOK_CROPS[name])
        save_resized(img, OUT / name, 1400)

    for name, (source, box) in GARMENTS.items():
        cropped = crop_frac(Image.open(find_source(source)), box)
        save_resized(cropped, OUT / name, 1000)

    tee = cutout_dark_background(Image.open(OUT / "top-white-tee.jpg"))
    tee.save(OUT / "top-white-tee.png")

    print(f"wrote {len(list(OUT.glob('*')))} files to {OUT}")


if __name__ == "__main__":
    main()
