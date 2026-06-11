import transformer_engine.pytorch as tep
import transformer_engine as te
from transformer_engine.common.recipe import DelayedScaling, MXFP8BlockScaling
import torch
import warnings
warnings.filterwarnings('ignore')

print("=== DelayedScaling with bf16 model ===")
try:
    with tep.fp8_autocast(enabled=True, fp8_recipe=DelayedScaling()):
        lin = tep.Linear(64, 64, bias=False).cuda().to(torch.bfloat16)
        x = torch.randn(4, 64, device='cuda', dtype=torch.bfloat16)
        y = lin(x)
        print("DelayedScaling + bf16: PASSED, shape:", y.shape)
except Exception as e:
    print("DelayedScaling + bf16 FAILED:", e)

print("")
print("=== MXFP8BlockScaling with bf16 model ===")
try:
    with tep.fp8_autocast(enabled=True, fp8_recipe=MXFP8BlockScaling()):
        lin2 = tep.Linear(64, 64, bias=False).cuda().to(torch.bfloat16)
        x2 = torch.randn(4, 64, device='cuda', dtype=torch.bfloat16)
        y2 = lin2(x2)
        print("MXFP8BlockScaling + bf16: PASSED, shape:", y2.shape)
except Exception as e:
    print("MXFP8BlockScaling + bf16 FAILED:", e)

print("")
print("=== fp8_autocast source (MXFP8 guard lines) ===")
import inspect
src = inspect.getsource(tep.fp8_autocast)
lines = src.split("\n")
for i, line in enumerate(lines):
    lower = line.lower()
    if any(k in lower for k in ['mxfp8', 'check_mx', 'supported', 'assert', 'raise', 'error']):
        print("  L%d: %s" % (i, line))
