import pathlib

path = r"d:\myDataManager\vscodeProject\Code_PaperTGRS\RONet_V7_V2.py"
raw = pathlib.Path(path).read_bytes()
print("Has BOM:", raw[:3] == b'\xef\xbb\xbf')
print("Has CRLF:", b'\r\n' in raw)
print("Size:", len(raw), "bytes")

lines = raw.decode('utf-8').splitlines()
for i, line in enumerate(lines[449:476], 450):
    print(f"{i}: {repr(line[:80])}")
