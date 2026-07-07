## Goal — Replace RONet_V13 with TAPPNet in training script, adapt forward interface, add TAPPNet losses

## Steps
- [x] Modify TAPPNet_Vyw_v1.py forward to return (main, aux, quality_info) during training
- [x] Replace all RONet_V13 instantiations with TAPPNet in TAPPNet_train_Vyw_v1.py
- [x] Add TAPPNet-specific quality regularization loss in loss.py
- [x] Update training loop to use new TAPPNet loss
- [x] Verify no import/syntax errors exist

## Verification — Run python import test on all three modified files
## Status — ✅ completed