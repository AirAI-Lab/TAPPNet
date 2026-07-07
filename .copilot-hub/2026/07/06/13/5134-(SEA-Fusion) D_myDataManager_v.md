## Goal - Fix all GSE.py tensor shape mismatch errors
## Steps
- [x] Read get_direction_edge_kernel and understand shape mismatch root cause
- [x] Fix h_kernel/v_kernel: replace 3x3 Sobel with 1x3/3x1 1D edge kernel
- [x] Fix diag45/diag135: embed 3x3 kernel into 5x5 zero tensor
- [x] Fix SobelGradientExtractor: average angle across channels to match [B,4,H,W] output
- [x] Run test and verify fix
## Verification - python GSE.py outputs correctly, RC=0
## Status - completed