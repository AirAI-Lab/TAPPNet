import sys; sys.path.insert(0,'.'); sys.path.insert(0,'D:\\myDataManager\\vscodeProject\\Code_PaperTGRS')
import torch
from RONet_V5 import RONet_V5

m = RONet_V5(num_classes=6).eval()
x = torch.randn(1,4,512,512)
with torch.no_grad():
    y = m(x)
    print('Output shape:', y.shape)
    print('SUCCESS: Full forward pass OK')
