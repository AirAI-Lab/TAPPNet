# RONet V2 — Design Rationale

## Motivation

The original RONet (RecallOrientedSegmentor) was built on a lightweight MobileNetV3-style backbone (~3.5 M params). While efficient, it struggles to match the accuracy of BiSeNet with ResNet‑18/34 on drone-view vehicle segmentation, especially for:

- **Small distant vehicles** — low‑capacity backbone lacks sufficient receptive field.
- **Occluded/overlapping instances** — simple MultiDilationConv (equal‑weight fuse) cannot capture multi‑range context selectively.
- **RGB+IR fusion** — single ModalityGate at each level is too coarse for fine‑grained cross‑modal alignment.
- **Boundary localization** — separate boundary head adds overhead without improving segmentation features directly.

RONet V2 retains the core design philosophy (rectangular prior, multi‑dilation context, modality gating) but upgrades every component to close the gap with BiSeNet while preserving the 4‑channel input and recall‑oriented objective.

---

## Architecture Overview

```
Input (B,4,H,W)
    │
    ▼
ResNet‑34 backbone (4‑channel stem, dilated stage 4)
    │
    ├─ c2 [B, 64, H/4, W/4]  ── VRPE ──► skip to dec_c3
    ├─ c3 [B,128, H/8, W/8]  ── VRPE ──► skip to dec_c4
    ├─ c4 [B,256, H/16,W/16] ── VRPE ──► skip to dec_c5
    └─ c5 [B,512, H/16,W/16] ── VRPE ──► MSDC ──► decoder
                                                    │
                                          ┌─────────┼─────────┐
                                     dec_c5    dec_c4    dec_c3
                                          │         │         │
                                          └─── bu_refine ────┘
                                                    │
                                                    ▼
                                              head (conv1x1)
                                                    │
                                                    ▼
                                              logits [B,C,H,W]
```

---

## Key Components

### 1. Stronger Backbone — ResNet‑34 with Dilated Stage 4

| Aspect | Original | V2 |
|--------|----------|----|
| Type | MobileNetV3‑style (DW convs) | ResNet‑34 (full conv) |
| Stem filters | `4→16→24` | `4→32→32→64` (3×3 convs) |
| Stage 4 stride | 2 → `1/32` | 1, dilation=2 → `1/16` |
| Params (backbone) | ~1.8 M | ~21 M |

**Why**: ResNet‑34 provides the feature capacity needed to distinguish small vehicles from background clutter. Dilated stage 4 keeps `1/16` spatial resolution without striding, preserving detail for dense prediction. The 3‑conv stem (instead of 7×7) avoids aggressive downsampling on drone imagery where vehicles occupy few pixels.

### 2. Vehicle Rectangular Prior Enhancement (VRPE)

Replaces the original `RectangularFeatureExtractor` (concat‑then‑fuse) with an attention‑gated variant.

```
Input ──► horizontal strip (1×k) DW ──┐
        ├── vertical strip (k×1) DW ──┼──► SE‑style gate ──► weighted sum ──► + input
        └── square 3×3 DW ────────────┘
```

**Improvements**:
- **Depthwise** convolutions keep overhead low.
- **Attention fusion** (not simple concat) lets the network adaptively weight strip vs. square features per spatial location.
- Applied at **every backbone stage**, not just high‑level features.
- Kernel size `k=7` gives wider strip coverage for large vehicles.

### 3. Multi‑Scale Dilated Context (MSDC)

A deeper replacement for both `MultiDilationConv` and `MultiScaleASPP`.

```
reduce 1×1 ──► 6× dilated DW (d=1,2,3,5,7,9) ──► branch attention ──► concat ──► fuse
            └── global pool + interpolate ────────┘
```

**Design choices**:
- **6 dilation rates** (1,2,3,5,7,9) cover fine details through large context in one shot.
- **Depthwise** branches keep computation manageable (each branch processes only `mid_ch` channels).
- **Branch‑level attention** (SENet‑style) learns which dilation range matters per sample — essential for varying vehicle sizes across drone altitudes.
- **Global branch** provides scene‑level context for background suppression.

### 4. Bidirectional Decoder

Simple top‑down only decoders lose fine boundary information. V2 adds a bottom‑up refinement pass.

```
Top-down:   c5 ─► dec_c5 ─► dec_c4 ─► dec_c3
Bottom-up:                                    ─► bu_refine (3×3 conv)
```

Each `DecoderBlock`:
1. 1×1 projection on both decoder and skip features (channel alignment)
2. Bilinear upsample (not transposed conv — no checkerboard artifacts)
3. Concat + two 3×3 convs for refinement

The bottom‑up `bu_refine` allows information from deeper stages to correct ambiguities at the highest resolution — critical for vehicle boundaries.

### 5. Multi‑Scale Auxiliary Supervision

Unlike the original, V2 produces auxiliary logits at three scales during training:

| Auxiliary | From | Upsample factor |
|-----------|------|----------------|
| `aux_c5` | After MSDC (512 ch) | ×32 |
| `aux_c4` | After VRPE(c4) (256 ch) | ×16 |
| `aux_c3` | After VRPE(c3) (128 ch) | ×8 |

These are **computed but not returned** from `forward()` by default (the training script uses `EnhancedOhemCELossWithDilation` which expects only the main logits). They are available for multi‑task or auxiliary‑loss training strategies.

### 6. Modality Fusion

V2 retains the `ModalityGate` (channel‑wise squeeze‑excitation gating for RGB+IR) but only at the **backbone output** stage. Unlike the original which gates every level, V2 relies on the shared backbone to fuse modalities early, and the gate serves as a refinement.

---

## Parameter Comparison

| Model | Total params | Backbone type | Input |
|-------|-------------|---------------|-------|
| RONet (original) | ~3.5 M | MobileNetV3‑style | 4ch |
| BiSeNet Res‑18 | ~13 M | ResNet‑18 | 3ch |
| **RONet V2** | **~26 M** | **ResNet‑34 (dilated)** | **4ch** |

---

## Training Compatibility

RONet V2 returns **only segmentation logits** `[B, C, H, W]` from `forward()`, unlike the original which optionally returns `(seg_logits, boundary_logits)`. The training code in `trainElse_cuda_UsingMyNetAndLoss_v4_v520_Bi.py` calls:

```python
objSeekerSegResult = objseekermodel(image_fusion)   # [B, C, H, W]
loss_objseeker, stat = loss(objSeekerSegResult, lb)  # EnhancedOhemCELossWithDilation
```

This is fully compatible. If auxiliary supervision is needed, override `forward()` or add a training wrapper.

---

## When to Use / Not Use

**Use RONet V2 when**:
- You need higher recall on small/distant vehicles.
- RGB+IR 4‑channel input is available.
- Model size ≤30 M is acceptable.
- Training from scratch or fine‑tuning with ≥50 epochs.

**Prefer original RONet when**:
- Real‑time inference (<10 ms) is required.
- Edge deployment (model <5 M) is necessary.
- You only have RGB input (3‑channel).
