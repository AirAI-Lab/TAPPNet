path = r'd:\myDataManager\vscodeProject\Code_PaperTGRS\RONet_V7_V2.py'

with open(path, 'r', encoding='utf-8') as f:
    content = f.read()

new_docstring = '''\n   轻量级C3多尺度上下文增强模块（替换原 c5 上的 RingASPP/DilatedASPP）\n\n   设计原理：\n   - 原 RingASPP 挂在 c5（stride=8, 32x32）上，但 c5 已具备全局感受野，\n     新增空洞卷积反而带来冗余，导致指标下降（No_MDASPP 消融实验证实）\n   - LightC3Enhance 挂在 c3（stride=4, 128ch, 64x64），此处分辨率更高，\n     语义适中，小目标（轿车、卡车等）的空间细节尚未被过度下采样\n   - 深度可分离空洞卷积（3x3 depthwise + 1x1 pointwise）保持轻量\n   - 无 512->256 信息瓶颈，无全局均值门控 -> 避免位置无关的尺度抑制\n   - 残差连接：enhance(c3) + c3，不干扰主干特征\n   '''

start = content.index('"""', content.index('class LightC3Enhance')) + 3
end = content.index('"""', start)
content = content[:start] + new_docstring + content[end:]

with open(path, 'w', encoding='utf-8') as f:
    f.write(content)
print('Docstring restored')
