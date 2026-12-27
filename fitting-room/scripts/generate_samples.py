"""Generate sample person and garment images for the fitting room demo."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parents[1] / "samples"
OUT.mkdir(parents=True, exist_ok=True)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def mix(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(lerp(a, b, t)) for a, b in zip(c1, c2))


def shade(color: tuple[int, int, int], amount: float) -> tuple[int, int, int]:
    if amount >= 0:
        return mix(color, (255, 255, 255), amount)
    return mix(color, (20, 16, 14), -amount)


def studio_bg(size: tuple[int, int]) -> Image.Image:
    w, h = size
    img = Image.new("RGB", size, (232, 224, 214))
    px = img.load()
    for y in range(h):
        t = y / max(h - 1, 1)
        row = mix((244, 238, 230), (214, 204, 192), t)
        for x in range(w):
            edge = abs(x - w / 2) / (w / 2)
            px[x, y] = mix(row, (196, 186, 174), edge * 0.18)
    return img


def draw_person() -> None:
    w, h = 720, 1080
    img = studio_bg((w, h))
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    skin = (214, 168, 136, 255)
    skin_shadow = (186, 138, 110, 255)
    hair = (46, 34, 30, 255)
    tank = (214, 206, 196, 255)
    shorts = (92, 86, 80, 255)

    # shadow under feet
    d.ellipse((250, 1000, 470, 1048), fill=(90, 78, 68, 50))

    # legs
    d.polygon([(292, 620), (338, 620), (328, 980), (286, 980)], fill=skin)
    d.polygon([(382, 620), (428, 620), (434, 980), (392, 980)], fill=skin)
    d.ellipse((276, 962, 338, 1004), fill=skin)
    d.ellipse((384, 962, 446, 1004), fill=skin)

    # shorts
    d.rounded_rectangle((286, 548, 434, 668), radius=28, fill=shorts)

    # torso / tank
    d.polygon([(292, 292), (428, 292), (446, 560), (274, 560)], fill=tank)
    d.polygon([(318, 292), (402, 292), (392, 338), (328, 338)], fill=skin)

    # arms
    d.polygon([(292, 304), (248, 330), (214, 560), (252, 572), (286, 360)], fill=skin)
    d.polygon([(428, 304), (472, 330), (506, 560), (468, 572), (434, 360)], fill=skin)
    d.ellipse((204, 548, 258, 602), fill=skin)
    d.ellipse((462, 548, 516, 602), fill=skin)

    # neck and head
    d.rounded_rectangle((334, 236, 386, 304), radius=16, fill=skin)
    d.ellipse((292, 108, 428, 268), fill=skin)
    d.ellipse((300, 168, 328, 196), fill=skin_shadow)
    d.ellipse((392, 168, 420, 196), fill=skin_shadow)

    # hair
    d.pieslice((286, 86, 434, 250), 180, 360, fill=hair)
    d.ellipse((286, 118, 330, 250), fill=hair)
    d.ellipse((390, 118, 434, 250), fill=hair)
    d.polygon([(300, 150), (360, 96), (420, 150), (400, 132), (360, 118), (320, 132)], fill=hair)

    # face
    d.ellipse((328, 176, 346, 190), fill=(52, 40, 36, 255))
    d.ellipse((374, 176, 392, 190), fill=(52, 40, 36, 255))
    d.arc((338, 206, 382, 236), 20, 160, fill=(150, 92, 82, 255), width=3)

    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    img = img.filter(ImageFilter.SMOOTH_MORE)
    img.save(OUT / "person.png", optimize=True)


def garment_canvas() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGBA", (640, 640), (0, 0, 0, 0))
    return img, ImageDraw.Draw(img)


def save_garment(img: Image.Image, name: str) -> None:
    img.save(OUT / name, optimize=True)


def draw_tee(color: tuple[int, int, int], name: str, stripe: tuple[int, int, int] | None = None) -> None:
    img, d = garment_canvas()
    body = [
        (210, 150),
        (250, 118),
        (390, 118),
        (430, 150),
        (500, 210),
        (456, 268),
        (430, 236),
        (438, 520),
        (202, 520),
        (210, 236),
        (184, 268),
        (140, 210),
    ]
    d.polygon(body, fill=color)
    d.polygon([(250, 118), (320, 168), (390, 118), (360, 118), (320, 146), (280, 118)], fill=shade(color, -0.12))
    if stripe:
        d.rectangle((202, 300, 438, 332), fill=stripe)
        d.rectangle((202, 352, 438, 368), fill=stripe)
    d.line([(210, 236), (202, 520), (438, 520), (430, 236)], fill=shade(color, -0.18), width=3)
    save_garment(img, name)


def draw_shirt(color: tuple[int, int, int], name: str) -> None:
    img, d = garment_canvas()
    d.polygon(
        [
            (200, 156),
            (248, 112),
            (392, 112),
            (440, 156),
            (512, 214),
            (462, 276),
            (432, 238),
            (444, 536),
            (196, 536),
            (208, 238),
            (178, 276),
            (128, 214),
        ],
        fill=color,
    )
    d.polygon([(248, 112), (320, 176), (392, 112)], fill=shade(color, 0.18))
    d.polygon([(300, 176), (320, 210), (340, 176), (332, 520), (308, 520)], fill=shade(color, -0.08))
    for y in (250, 310, 370, 430):
        d.ellipse((312, y, 328, y + 16), fill=shade(color, 0.35))
    save_garment(img, name)


def draw_coat(color: tuple[int, int, int], name: str) -> None:
    img, d = garment_canvas()
    d.polygon(
        [
            (176, 150),
            (236, 96),
            (404, 96),
            (464, 150),
            (548, 230),
            (492, 292),
            (456, 246),
            (478, 560),
            (162, 560),
            (184, 246),
            (148, 292),
            (92, 230),
        ],
        fill=color,
    )
    d.polygon([(236, 96), (320, 188), (404, 96), (372, 96), (320, 150), (268, 96)], fill=shade(color, -0.1))
    d.polygon([(300, 188), (320, 560), (340, 188)], fill=shade(color, -0.16))
    d.rectangle((214, 330, 268, 372), outline=shade(color, -0.2), width=3)
    d.rectangle((372, 330, 426, 372), outline=shade(color, -0.2), width=3)
    save_garment(img, name)


def draw_pants(color: tuple[int, int, int], name: str, jeans: bool = False) -> None:
    img, d = garment_canvas()
    d.polygon(
        [
            (214, 92),
            (426, 92),
            (446, 168),
            (430, 560),
            (348, 560),
            (320, 250),
            (292, 560),
            (210, 560),
            (194, 168),
        ],
        fill=color,
    )
    d.rectangle((214, 92, 426, 128), fill=shade(color, -0.12))
    if jeans:
        d.line((320, 128, 320, 250), fill=shade(color, 0.2), width=3)
        d.arc((250, 140, 310, 210), 200, 340, fill=shade(color, 0.18), width=3)
        d.arc((330, 140, 390, 210), 200, 340, fill=shade(color, 0.18), width=3)
    save_garment(img, name)


def draw_skirt(color: tuple[int, int, int], name: str) -> None:
    img, d = garment_canvas()
    d.polygon([(236, 120), (404, 120), (470, 500), (170, 500)], fill=color)
    d.rectangle((236, 120, 404, 156), fill=shade(color, -0.12))
    save_garment(img, name)


def draw_dress(color: tuple[int, int, int], name: str) -> None:
    img, d = garment_canvas()
    d.polygon(
        [
            (214, 150),
            (252, 112),
            (388, 112),
            (426, 150),
            (486, 214),
            (444, 262),
            (424, 230),
            (492, 540),
            (148, 540),
            (216, 230),
            (196, 262),
            (154, 214),
        ],
        fill=color,
    )
    d.polygon([(252, 112), (320, 164), (388, 112)], fill=shade(color, 0.16))
    d.ellipse((300, 300, 340, 340), fill=shade(color, -0.12))
    save_garment(img, name)


def draw_shoes(color: tuple[int, int, int], name: str, sneaker: bool = True) -> None:
    img, d = garment_canvas()
    def one(x: int) -> None:
        if sneaker:
            d.rounded_rectangle((x, 280, x + 200, 390), radius=36, fill=color)
            d.rounded_rectangle((x + 18, 250, x + 120, 320), radius=24, fill=shade(color, 0.08))
            d.rectangle((x + 16, 368, x + 188, 392), fill=shade(color, -0.18))
            d.arc((x + 70, 292, x + 150, 340), 200, 340, fill=shade(color, -0.2), width=4)
        else:
            d.polygon([(x + 20, 300), (x + 150, 286), (x + 206, 330), (x + 198, 384), (x + 16, 384)], fill=color)
            d.polygon([(x + 150, 286), (x + 206, 330), (x + 168, 330)], fill=shade(color, 0.12))
            d.rectangle((x + 16, 368, x + 198, 388), fill=shade(color, -0.2))

    one(70)
    one(370)
    save_garment(img, name)


def draw_scarf(color: tuple[int, int, int], name: str) -> None:
    img, d = garment_canvas()
    d.rounded_rectangle((250, 80, 390, 520), radius=40, fill=color)
    d.polygon([(250, 430), (390, 430), (410, 560), (230, 560)], fill=shade(color, -0.08))
    d.rectangle((250, 200, 390, 228), fill=shade(color, 0.18))
    d.rectangle((250, 248, 390, 264), fill=shade(color, 0.18))
    save_garment(img, name)


def main() -> None:
    draw_person()
    draw_tee((236, 228, 214), "top-ivory-tee.png")
    draw_tee((46, 78, 122), "top-navy-tee.png", stripe=(232, 224, 210))
    draw_shirt((244, 244, 240), "top-white-shirt.png")
    draw_coat((176, 132, 86), "outer-camel-coat.png")
    draw_coat((36, 40, 48), "outer-black-blazer.png")
    draw_pants((32, 34, 38), "bottom-black-trousers.png")
    draw_pants((58, 84, 128), "bottom-denim.png", jeans=True)
    draw_skirt((122, 78, 72), "bottom-wine-skirt.png")
    draw_dress((86, 104, 78), "dress-olive.png")
    draw_shoes((236, 236, 232), "shoes-white.png", sneaker=True)
    draw_shoes((92, 62, 42), "shoes-brown.png", sneaker=False)
    draw_scarf((154, 52, 52), "acc-red-scarf.png")
    print(f"wrote samples to {OUT}")


if __name__ == "__main__":
    main()
