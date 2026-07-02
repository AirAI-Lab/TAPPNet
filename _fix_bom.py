# Fix encoding: read BOM'd file, rewrite without BOM as clean UTF-8
path = r'd:\myDataManager\vscodeProject\Code_PaperTGRS\RONet_V7_V2.py'
with open(path, 'rb') as f:
    raw = f.read()
# Strip BOM if present
if raw[:3] == b'\xef\xbb\xbf':
    raw = raw[3:]
with open(path, 'wb') as f:
    f.write(raw)
print('BOM stripped, file rewritten as clean UTF-8')
