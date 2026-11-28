"""Download PeMSD7(L) from the STGCN authors' repository (pinned commit), verify, extract two CSV files. Stdlib only.
Checks: archive size and git blob SHA-1 (as published by the GitHub contents API for that file), member size and CRC-32 (zip directory), CSV shape.
The files are data only. Usage: python3 -I fetch_pemsd7l.py <data dir>"""
import hashlib, io, os, sys, urllib.request, zipfile, zlib
URL = "https://raw.githubusercontent.com/VeritasYin/STGCN_IJCAI-18/4ab75ab69af354d6a0ab86aefa082d389b187127/dataset/PeMSD7_Full.zip"
SIZE, BLOB = 29211203, "cdd7a6f80f6a33826bf25646e21d68cf0420b584"
MEMBERS = {"PeMSD7_V_1026.csv": (64965829, 0x86169261, 12672, 1026), "PeMSD7_W_1026.csv": (9250858, 0x2c37c615, 1026, 1026)}

data = os.path.abspath(sys.argv[1]); raw = os.path.join(data, "raw"); out = os.path.join(data, "pemsd7l")
os.makedirs(raw, exist_ok=True); os.makedirs(out, exist_ok=True); zp = os.path.join(raw, "PeMSD7_Full.zip")
if not os.path.exists(zp):
    with urllib.request.urlopen(URL, timeout=600) as r: b = r.read(SIZE + 1)
    open(zp + ".part", "wb").write(b); os.replace(zp + ".part", zp)
b = open(zp, "rb").read()
blob = hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()
if len(b) != SIZE or blob != BLOB: sys.exit(f"CHECKSUM MISMATCH size={len(b)} blob={blob} (delete {zp} and retry)")
print("archive ok; sha256", hashlib.sha256(b).hexdigest())
z = zipfile.ZipFile(io.BytesIO(b))
for name, (size, crc, rows, cols) in MEMBERS.items():
    d = z.read(name)                                   # exact member name; written to a fixed path (no extractall)
    if len(d) != size or zlib.crc32(d) != crc: sys.exit(f"member mismatch: {name}")
    lines = d.decode("ascii").split()
    if len(lines) != rows or any(l.count(",") != cols - 1 for l in lines): sys.exit(f"unexpected shape: {name} rows={len(lines)}")
    p = os.path.join(out, name); open(p + ".part", "wb").write(d); os.replace(p + ".part", p)
    print(name, rows, "x", cols, "sha256", hashlib.sha256(d).hexdigest())
