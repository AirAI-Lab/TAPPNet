import re

path = r"d:\myDataManager\vscodeProject\Code_PaperTGRS\RONet_V7_V2.py"
with open(path, "r", encoding="utf-8") as f:
    src = f.read()

# ===== Fix 1: __init__ block — swap old + broken-new for clean LightC3 block =====
old_init_block = """\
        # ====================== 消融开关3：形态学膨胀ASPP ======================
        self.use_morph_aspp = use_morph_aspp
        if self.use_morph_aspp:
              self.aspp_reduce = ConvBNReLU(512, 256, 1, padding=0)
              self.morph_aspp_c5 = RingASPP(256, 256)
              self.aspp_expand = ConvBNReLU(256, 512, 1, padding=0)
              self.aspp_gate_c5 = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Sigmoid()
            )
        else:
              self.aspp_reduce = self.morph_aspp_c5 = self.aspp_expand = self.aspp_gate_c5 = None
            # ====================== 消融开关3：LightC3增强（替代原RingASPP）======================
            self.use_morph_aspp = use_morph_aspp
            if self.use_morph_aspp:
                # 在c3(128ch, 64x64)上做轻量多尺度增强，替代原c5 ASPP
                self.lightc3_enhance = LightC3Enhance(channels=128, reduce=64, dilations=[1,2,3])
            else:
                self.lightc3_enhance = None"""

new_init_block = """\
        # ====================== 消融开关3：LightC3增强（替代原RingASPP）======================
        self.use_morph_aspp = use_morph_aspp
        if self.use_morph_aspp:
            # 在c3(128ch, 64x64)上做轻量多尺度增强，替代原c5 ASPP
            self.lightc3_enhance = LightC3Enhance(channels=128, reduce=64, dilations=[1,2,3])
        else:
            self.lightc3_enhance = None"""

count = src.count(old_init_block)
if count == 1:
    src = src.replace(old_init_block, new_init_block)
    print(f"Fixed __init__ block: replaced successfully.")
else:
    print(f"WARNING: __init__ old block found {count} times (expected 1).")

# ===== Fix 2: forward block — swap old + broken-new for clean LightC3 block =====
old_fwd_block = """\
        # 🔥 消融开关3：权重形态学膨胀ASPP
        if self.use_morph_aspp:
              aspp_gate_c5 = self.aspp_gate_c5(c5)
              c5_reduced = self.aspp_reduce(c5)
              morph_aspp_c5 = self.morph_aspp_c5(c5_reduced)
              morph_aspp_c5 = self.aspp_expand(morph_aspp_c5)
              c5 = c5 + aspp_gate_c5 * morph_aspp_c5
            # 🔥 消融开关3：LightC3增强（在c3上做多尺度增强，替代原c5 ASPP）
            if self.use_morph_aspp:
                c3 = self.lightc3_enhance(c3)"""

new_fwd_block = """\
        # 🔥 消融开关3：LightC3增强（在c3上做多尺度增强，替代原c5 ASPP）
        if self.use_morph_aspp:
            c3 = self.lightc3_enhance(c3)"""

count = src.count(old_fwd_block)
if count == 1:
    src = src.replace(old_fwd_block, new_fwd_block)
    print(f"Fixed forward block: replaced successfully.")
else:
    print(f"WARNING: forward old block found {count} times (expected 1).")

with open(path, "w", encoding="utf-8") as f:
    f.write(src)

print("Done!")
