import transformer_engine as te
import transformer_engine.pytorch as tep
import torch

try:
    import transformer_engine_extensions as tex
    HAS_TEX = True
except ImportError:
    tex = None
    HAS_TEX = False
    print("NOTE: transformer_engine_extensions not directly importable (may be bundled differently)")

p = torch.cuda.get_device_properties(0)
print("=== GPU ===")
print("Name:", p.name, "  SM", str(p.major)+str(p.minor), "  VRAM", p.total_memory//1024//1024, "MB")

print("")
print("=== check_mxfp8_support ===")
try:
    from transformer_engine.pytorch.fp8 import check_mxfp8_support
    result = check_mxfp8_support()
    print("check_mxfp8_support() =", result)
except ImportError:
    print("check_mxfp8_support: not found in fp8 module")
except Exception as e:
    print("check_mxfp8_support error:", e)

print("")
print("=== FP8 Recipe smoke test ===")
from transformer_engine.common.recipe import MXFP8BlockScaling, DelayedScaling
r = MXFP8BlockScaling()
print("MXFP8BlockScaling() OK")
print("  block_scaling_dim:", getattr(r, 'block_scaling_dim', 'N/A'))
print("  fp8_format:", getattr(r, 'fp8_format', 'N/A'))

print("")
print("=== tex FP8/MX symbols ===")
if HAS_TEX:
    keywords = ['fp8', 'mx', 'mxfp', 'block', 'blackwell', 'sm12']
    syms = [x for x in dir(tex) if any(k in x.lower() for k in keywords)]
    for s in sorted(syms):
        print("  tex." + s)
else:
    print("  (tex not available - checking via te internals)")
    try:
        import transformer_engine.cpp_extensions as tcpp
        keywords = ['fp8', 'mx', 'mxfp', 'block', 'blackwell', 'sm12']
        syms = [x for x in dir(tcpp) if any(k in x.lower() for k in keywords)]
        for s in sorted(syms):
            print("  tcpp." + s)
    except ImportError:
        print("  cpp_extensions also not available")

print("")
print("=== TE package metadata ===")
import importlib.metadata
try:
    meta = importlib.metadata.metadata("transformer-engine")
    print("Version:", meta["Version"])
    print("Requires-Python:", meta.get("Requires-Python", "?"))
except Exception as e:
    print("metadata error:", e)

print("")
print("=== TE installed files / build info ===")
import os, pathlib
te_path = pathlib.Path(te.__file__).parent
print("TE path:", te_path)
version_file = te_path / "VERSION"
if version_file.exists():
    print("VERSION file:", version_file.read_text().strip())
