path = r'd:\myDataManager\vscodeProject\Code_PaperTGRS\RONet_V7_V2.py'

with open(path, 'rb') as f:
    raw = f.read()

# Check BOM
print('BOM:', raw[:3].hex())

with open(path, 'r', encoding='utf-8') as f:
    content = f.read()

# Find the class and docstring
idx = content.index('class LightC3Enhance')
print(f'Class at pos {idx}')
print(f'Chars after class: {repr(content[idx:idx+100])}')

# Find all """ positions after class
d0 = content.index('"""', idx)  # opening
print(f'First """ at {d0}')
print(f'Content around first """: {repr(content[d0-10:d0+30])}')

d1 = content.index('"""', d0 + 3)  # closing
print(f'Second """ at {d1}')
print(f'Content around second """: {repr(content[d1-10:d1+30])}')

# Check BOM at start
print(f'File starts with BOM: {content[0] == "\ufeff"}')
print(f'First 3 bytes hex: {content[:3].encode("utf-8").hex()}')
