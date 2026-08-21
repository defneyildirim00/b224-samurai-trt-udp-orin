"""SAMURAI as a frame-by-frame (streaming) tracker: init(rgb, xywh) / step(rgb).

SAM 2's official `init_state()` loads the WHOLE video up front, which makes it
unusable for live/realtime tracking. This adapter builds the `inference_state`
by hand instead and appends frames to it as they arrive, running each one
through `_run_single_frame_inference` — so SAMURAI works on a UDP stream and in
the latency-aware benchmark exactly like the other trackers here.

Model is selected with the SAMURAI_MODEL env var (tiny|small|base_plus|large,
default tiny, which is what the b224_samurai/l224_samurai cascades use).

Notes specific to this Jetson (JetPack 5.1.2, torch 2.1, Python 3.8):
  * SAMURAI's own setup.py claims torch>=2.3.1 and python>=3.10, but nothing in
    the inference path needs either — we put <repo>/sam2 on sys.path instead of
    pip-installing it, and the SAM2.1 package compiles and runs fine on 3.8.
  * The SAM2.1 Hiera Tiny checkpoint is hard-linked from trackers/DAM4SAM (same
    file: SHA-256 7402e0d8...34be69, verified against the official URL in the
    reference installer), so it is not downloaded twice.
  * This torch has no Flash Attention v2, so SAM 2 warns once and takes the math
    SDPA path. Expect a heavy step to cost ~100-300 ms here; the cascade only
    pays that when LoRAT is actually lost.
"""
import os
import sys
import math
from collections import OrderedDict

import numpy as np

import os
# Every path is resolved from where THIS repo was cloned, so it works wherever it
# lands. setup_model.sh writes the same values into the launcher scripts.
ROOT = os.environ.get("REPO_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SAMURAI_REPO = os.environ.get(
    "SAMURAI_ROOT", os.path.join(ROOT, "third_party", "SAMURAI"))

CFG = {
    "tiny":      "configs/samurai/sam2.1_hiera_t.yaml",
    "small":     "configs/samurai/sam2.1_hiera_s.yaml",
    "base_plus": "configs/samurai/sam2.1_hiera_b+.yaml",
    "large":     "configs/samurai/sam2.1_hiera_l.yaml",
}
CKPT = {
    "tiny":      "sam2.1_hiera_tiny.pt",
    "small":     "sam2.1_hiera_small.pt",
    "base_plus": "sam2.1_hiera_base_plus.pt",
    "large":     "sam2.1_hiera_large.pt",
}

# same normalization constants SAM 2's misc.load_video_frames uses
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def _sigmoid(x):
    """Overflow-safe sigmoid. When the target disappears completely SAM 2's
    logits can go below -100, and the naive 1/(1+exp(-x)) form then evaluates
    exp(+800) -> OverflowError."""
    x = float(x)
    if not math.isfinite(x):        # fp16 autocast can produce NaN/inf
        return 0.0 if (x != x or x < 0) else 1.0
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)                 # very negative x underflows to 0.0, no error
    return e / (1.0 + e)


def build(repo_path=None, device="auto"):
    repo = os.path.abspath(repo_path or SAMURAI_REPO)
    sam2_dir = os.path.join(repo, "sam2")
    if not os.path.isdir(sam2_dir):
        raise FileNotFoundError(
            f"SAMURAI repo not found at {repo}. Clone yangchris11/samurai at commit "
            "76ba195984892b0d1e3db5d9c9f90bb62175680a into trackers/SAMURAI.")
    if sam2_dir not in sys.path:
        sys.path.insert(0, sam2_dir)

    import torch
    from sam2.build_sam import build_sam2_video_predictor

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = os.environ.get("SAMURAI_MODEL", "tiny")
    if model not in CFG:
        raise ValueError(f"unknown SAMURAI_MODEL={model!r}; choose {list(CFG)}")
    ckpt = os.path.join(sam2_dir, "checkpoints", CKPT[model])
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"SAM2 checkpoint missing: {ckpt}")
    predictor = build_sam2_video_predictor(CFG[model], ckpt, device=device)
    print(f">> SAMURAI streaming adapter | model={model} | device={device}")
    return _SamuraiLive(predictor, device)


class _SamuraiLive:
    def __init__(self, predictor, device):
        import torch
        self.torch = torch
        self.p = predictor
        self.device = device
        self.state = None
        self._mean = torch.tensor(_MEAN).view(3, 1, 1)
        self._std = torch.tensor(_STD).view(3, 1, 1)

    # ---- frame preprocessing: RGB numpy -> normalized (3,S,S) CPU tensor ----
    def _prep(self, rgb):
        import cv2
        S = self.p.image_size
        img = cv2.resize(rgb, (S, S), interpolation=cv2.INTER_LINEAR)
        t = self.torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        t = (t - self._mean) / self._std
        return t                      # kept on CPU (offload_video_to_cpu behaviour)

    def _ctx(self):
        torch = self.torch
        if self.device == "cuda":
            return torch.autocast("cuda", dtype=torch.float16)

        class _N:                     # cpu: no autocast
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        return _N()

    def init(self, rgb, bbox):
        """bbox: [x, y, w, h] in image pixels."""
        torch = self.torch
        H, W = rgb.shape[:2]
        x, y, w, h = [float(v) for v in bbox]

        # reset SAMURAI's above-the-model KF / stability state (new sequence)
        m = self.p
        m.kf_mean = None
        m.kf_covariance = None
        m.stable_frames = 0

        # build inference_state by hand: init_state() without the video loading
        st = {}
        st["images"] = [self._prep(rgb)]        # a growable, indexable list
        st["num_frames"] = 1
        st["offload_video_to_cpu"] = True
        st["offload_state_to_cpu"] = False
        st["video_height"] = H
        st["video_width"] = W
        st["device"] = torch.device(self.device)
        st["storage_device"] = torch.device(self.device)
        st["point_inputs_per_obj"] = {}
        st["mask_inputs_per_obj"] = {}
        st["cached_features"] = {}
        st["constants"] = {}
        st["obj_id_to_idx"] = OrderedDict()
        st["obj_idx_to_id"] = OrderedDict()
        st["obj_ids"] = []
        st["output_dict"] = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
        st["output_dict_per_obj"] = {}
        st["temp_output_dict_per_obj"] = {}
        st["consolidated_frame_inds"] = {"cond_frame_outputs": set(),
                                         "non_cond_frame_outputs": set()}
        st["tracking_has_started"] = False
        st["frames_already_tracked"] = {}

        with torch.inference_mode(), self._ctx():
            self.p._get_image_feature(st, frame_idx=0, batch_size=1)   # warm + cache
            self.p.add_new_points_or_box(st, box=(x, y, x + w, y + h),
                                         frame_idx=0, obj_id=0)
            self.p.propagate_in_video_preflight(st)
        self.state = st

    def step(self, rgb):
        """Returns (bbox_xywh | None, score, extra)."""
        torch = self.torch
        st = self.state
        if st is None:
            raise RuntimeError("step() before init()")
        st["images"].append(self._prep(rgb))
        st["num_frames"] += 1
        fi = st["num_frames"] - 1

        with torch.inference_mode(), self._ctx():
            out, pred_masks = self.p._run_single_frame_inference(
                inference_state=st,
                output_dict=st["output_dict"],
                frame_idx=fi,
                batch_size=1,
                is_init_cond_frame=False,
                point_inputs=None,
                mask_inputs=None,
                reverse=False,
                run_mem_encoder=True,
            )
            st["output_dict"]["non_cond_frame_outputs"][fi] = out
            self.p._add_output_per_object(st, fi, out, "non_cond_frame_outputs")
            st["frames_already_tracked"][fi] = {"reverse": False}
            _, video_res_masks = self.p._get_orig_video_res_output(st, pred_masks)

        m = video_res_masks[0][0].float().cpu().numpy()
        # REAL SAMURAI confidence: the max mask-pixel logit is not an identity or
        # confidence signal and sits at ~1 for almost any non-empty mask. Use the
        # predicted-IoU the model itself uses to pick candidates, blended with the
        # Kalman IoU at the config's weight, then gate it by object presence.
        try:
            iou_score = float(out["best_iou_score"].detach().float().reshape(-1)[0].item())
        except Exception:
            iou_score = 0.0
        try:
            obj_logit = float(out["object_score_logits"].detach().float().reshape(-1)[0].item())
            obj_prob = _sigmoid(obj_logit)
        except Exception:
            obj_prob = 1.0
        try:
            kf = out.get("kf_score")
            kf_score = None if kf is None else float(kf.detach().float().reshape(-1)[0].item())
        except Exception:
            kf_score = None
        w = float(getattr(self.p, "kf_score_weight", 0.25))
        quality = iou_score if kf_score is None else ((1.0 - w) * iou_score + w * kf_score)
        score = float(np.clip(quality, 0.0, 1.0) * np.clip(obj_prob, 0.0, 1.0))

        nz = np.argwhere(m > 0.0)
        if len(nz) == 0:
            return None, score, {"status": "lost"}
        y0, x0 = nz.min(axis=0).tolist()
        y1, x1 = nz.max(axis=0).tolist()
        return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)], score, {
            "sam_iou": iou_score, "sam_kf_iou": kf_score, "object_prob": obj_prob}
