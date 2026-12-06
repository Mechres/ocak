#!/usr/bin/env python3
"""Writes the synthetic scanned-PDF fixtures used by documents/pdfimg.rs tests (standard library only).

Every image has a known pixel pattern so the tests can compare exact output pixels. scan-jpeg.pdf (DCT) and
text-layer.pdf come from ImageMagick / LibreOffice and are not produced here.
Run: python3 make_fixtures.py
"""
import zlib

W, H = 500, 400  # 200k pixels: above the 160k pixels a page image must have


def pdf(objects, root=1):
    """objects: {id: bytes of the object body (without 'N 0 obj' / 'endobj')}."""
    out = bytearray(b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n")
    offs = {}
    for oid in sorted(objects):
        offs[oid] = len(out)
        out += b"%d 0 obj\n" % oid + objects[oid] + b"\nendobj\n"
    xref = len(out)
    n = max(objects) + 1
    out += b"xref\n0 %d\n" % n + b"0000000000 65535 f \n"
    for i in range(1, n):
        out += b"%010d 00000 n \n" % offs[i] if i in offs else b"0000000000 65535 f \n"
    out += b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (n, root, xref)
    return bytes(out)


def stream(dict_body, data):
    return b"<< " + dict_body + b" /Length %d >>\nstream\n" % len(data) + data + b"\nendstream"


def image(w, h, cs, bpc, data, extra=b"", filt=b"/Filter /FlateDecode", compress=True):
    body = zlib.compress(data) if compress else data
    return stream(b"/Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace %s /BitsPerComponent %d %s %s" % (w, h, cs, bpc, filt, extra), body)


def single_page(img_obj, w=W, h=H, extra_objs=None):
    """Catalog, Pages (resources on the page), one page drawing image /Im0."""
    objs = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        3: b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>" % (w, h),
        4: img_obj,
        5: stream(b"", b"q %d 0 0 %d 0 0 cm /Im0 Do Q" % (w, h)),
    }
    objs.update(extra_objs or {})
    return pdf(objs)


def pack_bits(rows, bpc):
    """rows: list of lists of sample values -> packed bytes, each row padded to a byte."""
    out = bytearray()
    for row in rows:
        acc, n = 0, 0
        for v in row:
            acc = (acc << bpc) | v
            n += bpc
            while n >= 8:
                out.append((acc >> (n - 8)) & 0xFF)
                n -= 8
        if n:
            out.append((acc << (8 - n)) & 0xFF)
    return bytes(out)


def write(name, data):
    open(name, "wb").write(data)
    print(name, len(data))


# 1-bit gray: 10 px squares, 1 = white
write("gray1.pdf", single_page(image(W, H, b"/DeviceGray", 1, pack_bits([[1 if (x // 10 + y // 10) % 2 == 0 else 0 for x in range(W)] for y in range(H)], 1))))

# RGB 8-bit with the PNG "Sub" predictor (Flate /Predictor 15)
rows = bytearray()
for y in range(H):
    raw = bytearray()
    for x in range(W):
        raw += bytes([x % 256, y % 256, (x + y) % 256])
    rows.append(1)  # Sub
    rows += bytes((raw[i] - (raw[i - 3] if i >= 3 else 0)) & 0xFF for i in range(len(raw)))
write("rgb8-predictor.pdf", single_page(image(W, H, b"/DeviceRGB", 8, bytes(rows), b"/DecodeParms << /Predictor 15 /Colors 3 /BitsPerComponent 8 /Columns %d >>" % W)))

# Indexed (RGB palette of 16), 4 bits per pixel
palette = bytes(v for i in range(16) for v in (i * 16, 255 - i * 16, (i * 37) % 256))
write("indexed4.pdf", single_page(image(W, H, b"[/Indexed /DeviceRGB 15 <%s>]" % palette.hex().encode(), 4, pack_bits([[(x // 25 + y // 25) % 16 for x in range(W)] for y in range(H)], 4))))

# Gray 8-bit with /Decode [1 0] (inverted)
write("gray8-inverted.pdf", single_page(image(W, H, b"/DeviceGray", 8, bytes(x * 255 // (W - 1) for y in range(H) for x in range(W)), b"/Decode [1 0]")))

# CMYK 8-bit: pure magenta + yellow = red
write("cmyk8.pdf", single_page(image(W, H, b"/DeviceCMYK", 8, bytes([0, 255, 255, 0]) * (W * H))))

# ICCBased with N 3 (the profile data itself is not read)
write("icc-rgb.pdf", single_page(image(W, H, b"[/ICCBased 6 0 R]", 8, bytes([10, 200, 30]) * (W * H)), extra_objs={6: stream(b"/N 3 /Alternate /DeviceRGB", b"profile")}))

# Resources inherited from the Pages node; a small logo next to the page image; page 2's image inside a Form XObject;
# page 3 without any image. Page images are flat gray 100 / 150.
def flat(v, w, h):
    return image(w, h, b"/DeviceGray", 8, bytes([v]) * (w * h))

objs = {
    1: b"<< /Type /Catalog /Pages 2 0 R >>",
    2: b"<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 /Resources << /XObject << /Logo 6 0 R /Scan 7 0 R /Fm 8 0 R >> >> >>",
    3: b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 500 400] /Contents 9 0 R >>",
    4: b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 500 400] /Contents 10 0 R >>",
    5: b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 500 400] /Contents 11 0 R >>",
    6: flat(30, 40, 40),
    7: flat(100, W, H),
    8: stream(b"/Type /XObject /Subtype /Form /BBox [0 0 500 400] /Resources << /XObject << /Inner 12 0 R >> >>", b"q 500 0 0 400 0 0 cm /Inner Do Q"),
    9: stream(b"", b"q 40 0 0 40 0 0 cm /Logo Do Q q 500 0 0 400 0 0 cm /Scan Do Q"),
    10: stream(b"", b"/Fm Do"),
    11: stream(b"", b"0 0 m 10 10 l S"),
    12: flat(150, W, H),
}
write("inherited.pdf", pdf(objs))

# Twelve pages of one flat gray each (20 * page number), to check the page cap and the total.
objs = {1: b"<< /Type /Catalog /Pages 2 0 R >>", 2: b"<< /Type /Pages /Kids [%s] /Count 12 >>" % b" ".join(b"%d 0 R" % (10 + i) for i in range(12))}
for i in range(12):
    objs[10 + i] = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 500 400] /Resources << /XObject << /Im0 %d 0 R >> >> /Contents 50 0 R >>" % (30 + i)
    objs[30 + i] = flat(20 * (i + 1), W, H)
objs[50] = stream(b"", b"q 500 0 0 400 0 0 cm /Im0 Do Q")
write("twelve-pages.pdf", pdf(objs))

# Fax / JBIG2 / JPEG 2000 / stencil masks: refused by name or skipped (the data is a placeholder).
for tag, filt in [("ccitt", b"/Filter /CCITTFaxDecode /DecodeParms << /K -1 /Columns 500 >>"), ("jbig2", b"/Filter /JBIG2Decode"), ("jpx", b"/Filter /JPXDecode")]:
    write(f"{tag}.pdf", single_page(image(W, H, b"/DeviceGray", 1, b"\x00" * 64, filt=filt, compress=False)))
write("stencil.pdf", single_page(image(W, H, b"/DeviceGray", 1, b"\x00" * (W * H // 8), extra=b"", filt=b"/ImageMask true /Filter /FlateDecode").replace(b"/ColorSpace /DeviceGray ", b"")))
