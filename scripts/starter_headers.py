#!/usr/bin/env python3
"""Makes the header copies in crates/ocak-server/src/starter/ (see starter.rs): metadata and tensor list of a tested GGUF
model without its tokenizer and weights, so the first-start picks can be checked against a PC without a download.

    scripts/starter_headers.py ~/models/Model-Q4_K_M.gguf [more parts or models]

Parts of a split model go into one file. Each file: per part, u64 size of the original file, u64 length, header; gzip."""
import gzip, os, re, struct, sys

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def header(path):
    f = open(path, "rb")
    u = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
    string = lambda: f.read(u("Q"))

    def skip(t):
        if t == 8:
            f.seek(u("Q"), 1)
        elif t == 9:
            e, n = u("I"), u("Q")
            if e in SIZES:
                f.seek(SIZES[e] * n, 1)
            else:
                for _ in range(n):
                    skip(e)
        else:
            f.seek(SIZES[t], 1)

    def raw(a):
        b = f.tell()
        f.seek(a)
        r = f.read(b - a)
        return r

    assert f.read(4) == b"GGUF"
    version, n_tensors, n_kv = u("I"), u("Q"), u("Q")
    kv, kept = b"", 0
    for _ in range(n_kv):
        at = f.tell()
        key = string()
        skip(u("I"))
        if not key.startswith((b"tokenizer.", b"general.description", b"quantize.")):
            kv += raw(at)
            kept += 1
    at = f.tell()
    for _ in range(n_tensors):
        string()
        f.seek(8 * u("I") + 12, 1)
    return b"GGUF" + struct.pack("<IQQ", version, n_tensors, kept) + kv + raw(at)


out_dir = os.path.join(os.path.dirname(__file__), "../crates/ocak-server/src/starter")
os.makedirs(out_dir, exist_ok=True)
models = {}
for p in sys.argv[1:]:
    models.setdefault(re.sub(r"-\d{5}-of-\d{5}\.gguf$|\.gguf$", "", os.path.basename(p)), []).append(p)
for name, parts in models.items():
    blob = b""
    for p in sorted(parts):
        h = header(p)
        blob += struct.pack("<QQ", os.path.getsize(p), len(h)) + h
    z = gzip.compress(blob, 9, mtime=0)
    open(os.path.join(out_dir, name + ".gz"), "wb").write(z)
    print(f"{name}: {len(blob)} -> {len(z)} bytes")
