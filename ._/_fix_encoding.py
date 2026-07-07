import re

path = r'd:\myDataManager\vscodeProject\Code_PaperTGRS\RONet_V7_V2.py'

with open(path, 'r', encoding='utf-8') as f:
    content = f.read()

# Fix 1: garbled init comment → proper split
old1 = '# 6. \xe7\x9b\x8f\xe7\xa0\xb2\xe6\x99\xb6?       self.dec_c5 = DecoderBlock(512,256,256)'
# Actually let's just find any line matching the pattern with garbled chars
content = re.sub(
    r'# 6\. .+self\.dec_c5 = DecoderBlock\(512,256,256\)',
    '# 6. 解码器\n        self.dec_c5 = DecoderBlock(512,256,256)',
    content
)

# Fix 2: duplicate forward comment
content = content.replace(
    '# 解码输出        # 解码输出',
    '# 解码输出'
)

with open(path, 'w', encoding='utf-8') as f:
    f.write(content)

print("Fixed.")
