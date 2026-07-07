## Tech Stack
- PyTorch, conda SEA-Fusion env

## Resolved
- GSE.py RuntimeErrors: get_direction_edge_kernel returns 3x3 irrespective of kernel_size param
  - Fix: use explicit 1D kernel [-0.5,0,0.5] for 1x7/7x1 conv layers
  - Fix: embed 3x3 diagonal kernel into 5x5 zero tensor for 5x5 conv layers
  - Fix: average angle [B,C,H,W] across channels via grad_mag-weighted mean for [B,4,H,W] direction weights

## Conventions
- TAPPNet forward: when training=True, returns (main_logits, aux_logits, quality_info_dict); when False, returns main_logits only
- QualityRegularizationLoss: takes quality_info dict, returns (loss, stat_dict)
- TAPPNetCompositeLoss: wraps existing losses + quality regularization
- AdaptiveModalFusion: uses GSE_V2_Physics dual_modal mode internally
  - Phase 1: GSE _encode_single per modality (DoG + 4-direction + geometry)
  - Phase 2: cross_align for cross-modal physics consistency
  - Phase 3: 3-pathway fusion with phys_mod spatial modulation
  - Default AMF(channels) unchanged; optional return_physics_loss for training
