"""
Export LoRAT B-224 to ONNX, then build an FP16 TensorRT engine for this Jetson.

The exported graph is the whole `LoRAT_DINOv2.forward(z, x, z_feat_mask)` — the
same call lorat_infer.LoRATTracker.track() makes — so nothing about the
pre/post-processing changes. LoRA is already merged into the base weights by the
official builder (`optimize_for_inference=True`), so the engine carries the
trained weights, not an approximation. trt_lorat.TRTLoRATModel then loads the
result and stands in for `self.model`; every other step is untouched.

Two deliberate deviations, both behaviour-preserving:

  * `Attention.fused_attn` is switched off for the export. That flag only selects
    between F.scaled_dot_product_attention and the explicit
    `softmax(q·kᵀ·scale)·v` written right below it in the same class — identical
    maths, and the explicit form is what exports cleanly. TensorRT re-fuses it
    into its own MHA kernel anyway.
  * `z_feat_mask` is taken as int32 (TRT 8.5 has no int64); it is cast back to
    long inside the graph before the embedding gather.

Shapes are fully static (batch 1) — that is what lets TensorRT plan ahead, and
it is why the engine refuses any other input size at runtime.

The engine it writes is valid for THIS device and THIS TensorRT only. It is
never committed; setup_engine.sh builds it on the machine that will run it.

    ./setup_engine.sh                       # normal yol
    venv/bin/python src/export_lorat_trt.py # elle
"""
import os
import sys
import argparse
import shutil
import subprocess
import time

import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# Every path is resolved from where THIS repo was cloned, so it works wherever it
# lands. env.sh exports the same values into the launcher scripts.
ROOT = os.environ.get("REPO_ROOT", os.path.dirname(_HERE))
OUT_DIR = os.environ.get("ENGINE_DIR", os.path.join(ROOT, "weights", "lorat_trt"))

VARIANT = "lorat_b224"
WEIGHT_FILE = "base.bin"

# TensorRT's workspace is a build-time scratch budget, not a runtime allocation:
# the bigger it is the more kernel candidates trtexec is allowed to try.
WORKSPACE_MB = int(os.environ.get("TRT_WORKSPACE_MB", "8192"))


def find_trtexec():
    """JetPack ships it under /usr/src/tensorrt; honour TRTEXEC / PATH first."""
    for cand in (os.environ.get("TRTEXEC"),
                 shutil.which("trtexec"),
                 "/usr/src/tensorrt/bin/trtexec"):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise SystemExit(
        "trtexec bulunamadi. JetPack'te /usr/src/tensorrt/bin/trtexec olur.\n"
        "  Baska yerdeyse: TRTEXEC=/yol/trtexec ./setup_engine.sh")


def paths():
    return (os.path.join(OUT_DIR, f"{VARIANT}.onnx"),
            os.path.join(OUT_DIR, f"{VARIANT}_fp16.engine"))


class TRTWrapper(nn.Module):
    """Static forward: (z, x, z_feat_mask_int32) -> (score_map, boxes).

    Also flattens the dict the model returns — ONNX outputs are positional.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, z, x, z_feat_mask):
        out = self.model(z=z, x=x, z_feat_mask=z_feat_mask.long())
        return out["score_map"], out["boxes"]


def build_model():
    from lorat_infer import LoRATTracker, VARIANTS
    wp = os.path.join(ROOT, "weights", "lorat", WEIGHT_FILE)
    if not os.path.isfile(wp):
        raise SystemExit(f"agirlik yok: {wp}\n  once: ./setup_model.sh")
    # amp=False -> fp32 weights; TensorRT does the fp16 conversion itself, and it
    # decides per-layer where fp16 is safe.
    trk = LoRATTracker(VARIANT, weight_path=wp, device="cuda", amp=False)
    model = trk.model.eval()

    # export-friendly attention (see module docstring)
    n = 0
    for m in model.modules():
        if hasattr(m, "fused_attn") and m.fused_attn:
            m.fused_attn = False
            n += 1
    print(f"[export] switched {n} attention blocks to the explicit path")

    v = VARIANTS[VARIANT]
    zw, zh = v["template_size"]
    xw, xh = v["search_region_size"]
    fw, fh = v["template_feat_size"]
    return model, (zh, zw), (xh, xw), (fh, fw)


def export_onnx():
    os.makedirs(OUT_DIR, exist_ok=True)
    onnx_path, _ = paths()
    model, (zh, zw), (xh, xw), (fh, fw) = build_model()
    wrapper = TRTWrapper(model).eval().cuda()

    # Shape-correct dummy inputs; the values do not matter, only the shapes are
    # recorded into the graph. The mask's centre block mirrors a real template.
    z = torch.randn(1, 3, zh, zw, device="cuda")
    x = torch.randn(1, 3, xh, xw, device="cuda")
    mask = torch.zeros(1, fh, fw, dtype=torch.int32, device="cuda")
    mask[:, fh // 4: 3 * fh // 4, fw // 4: 3 * fw // 4] = 1

    with torch.no_grad():
        sm, bx = wrapper(z, x, mask)
    print(f"[torch] score_map {tuple(sm.shape)}  boxes {tuple(bx.shape)}")

    with torch.no_grad():
        torch.onnx.export(
            wrapper, (z, x, mask), onnx_path,
            input_names=["z", "x", "z_feat_mask"],
            output_names=["score_map", "boxes"],
            opset_version=16,
            # torch's ONNX constant folder trips over the token_type_embed gather
            # ("two devices, cuda:0 and cpu" inside index_select). TensorRT folds
            # constants itself at build time, so we simply skip torch's pass.
            do_constant_folding=False,
            dynamic_axes=None,          # fully static shapes
        )
    print(f"[onnx] wrote {onnx_path} ({os.path.getsize(onnx_path) / 1e6:.0f} MB)")
    del wrapper, model
    torch.cuda.empty_cache()


def build_engine():
    onnx_path, engine_path = paths()
    if not os.path.isfile(onnx_path):
        raise SystemExit(f"onnx yok: {onnx_path}")
    trtexec = find_trtexec()
    # Write to a .part and rename only on success, so an interrupted build can
    # never leave a half-written engine that later looks valid.
    part = engine_path + ".part"
    cmd = [trtexec, f"--onnx={onnx_path}", f"--saveEngine={part}",
           "--fp16", f"--memPoolSize=workspace:{WORKSPACE_MB}"]
    print("[trtexec]", " ".join(cmd))
    t0 = time.time()
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        if os.path.exists(part):
            os.remove(part)
        raise SystemExit("[engine] trtexec basarisiz")
    os.replace(part, engine_path)
    print(f"[engine] wrote {engine_path} "
          f"({os.path.getsize(engine_path) / 1e6:.0f} MB, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="LoRAT B-224 -> ONNX -> TensorRT FP16")
    ap.add_argument("--onnx-only", action="store_true",
                    help="stop after the ONNX step")
    ap.add_argument("--keep-onnx", action="store_true",
                    help="keep the 353 MB intermediate (default: delete it)")
    a = ap.parse_args()

    print(f"\n================ {VARIANT} ================")
    export_onnx()
    if not a.onnx_only:
        build_engine()
        if not a.keep_onnx:
            onnx_path, _ = paths()
            os.remove(onnx_path)
            print(f"[onnx] removed intermediate ({os.path.basename(onnx_path)}); "
                  f"--keep-onnx to keep it")
