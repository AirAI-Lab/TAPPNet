# Extract exact text content for replacement
with open(r'd:\myDataManager\vscodeProject\Code_PaperTGRS\RONet_V7_V2.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Extract lines 164-465 (the sections I need to modify)
lines = content.split('\n')
for i in range(163, 465):
    print(f'L{i+1}: {repr(lines[i])}')
