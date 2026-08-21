"""Uniform tracker interface for track_live.py — the LoRAT B-224 + SAMURAI cascade only.

The benchmark this was extracted from carries six tracker families behind one
API; this repo carries one, so everything about the others is gone. Boxes are
xywh at this boundary, whatever the model uses internally.
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("REPO_ROOT", os.path.dirname(_HERE))

# One frozen profile, two ways to run its LIGHT branch: torch or the TensorRT
# engine. cascade_profiles applies the profile to the environment BEFORE the
# build (cascade_infer and samurai_infer read every setting from os.environ,
# exactly like the reference implementation) and asserts afterwards that nothing
# drifted.
#
# The "_trt_fp16" suffix is stripped BEFORE the profile is looked up, so both
# keys resolve to the SAME frozen profile entry. That is deliberate: this repo
# exists for benchmark parity, and a second profile entry for the engine could
# drift from the torch one. Only the light branch's backend changes; every
# threshold stays byte-identical.
#
# The precision is part of the key — b224_samurai_trt_fp16, never a bare
# "_trt" — so a result can never leave it ambiguous which engine produced it.
BASE = "b224_samurai"
PRECISIONS = ("fp16", "int8")
KEYS = {BASE} | {BASE + "_trt_" + p for p in PRECISIONS}


def _split_key(tracker_key):
    """('b224_samurai_trt_fp16') -> ('b224_samurai', True, 'fp16')."""
    for p in PRECISIONS:
        suffix = "_trt_" + p
        if tracker_key.endswith(suffix):
            return tracker_key[:-len(suffix)], True, p
    return tracker_key, False, "fp16"

# The cascade's light branch is LoRAT B-224, and cascade_infer asks us where its
# weights are (by tracker key, since upstream supports several variants). Keep
# the name it imports.
_LORAT_WEIGHTS = {
    "lorat_b224": ("base.bin", "LoRAT-B-224.bin", "B-224.bin", "lorat_b224.bin"),
}


def _lorat_weight_path(tracker_key):
    for fname in _LORAT_WEIGHTS.get(tracker_key, ()):
        cand = os.path.join(ROOT, "weights", "lorat", fname)
        if os.path.isfile(cand):
            return cand
    return None


class UnifiedTracker:
    def __init__(self, impl):
        self._impl = impl
        self._last_box = None
        self.n_no_box = 0        # frames the cascade produced no box at all
        self.last_status = None  # which branch produced this frame

    def init(self, rgb, bbox_xywh):
        box = [float(v) for v in bbox_xywh]
        self._last_box = list(box)
        self._impl.init(rgb, box)

    def track(self, rgb):
        """Returns (bbox_xywh list, score)."""
        box, score, extra = self._impl.step(rgb)
        self.last_status = (extra or {}).get("status")
        # The cascade can legitimately return nothing (its light tracker lost the
        # target and there is nothing safe to coast from). Callers here want one
        # box per frame, so hold the last one and count how often it happened.
        if box is None:
            self.n_no_box += 1
            box = list(self._last_box) if self._last_box is not None else None
        else:
            box = [float(v) for v in box]
            self._last_box = list(box)
        return box, (float(score) if score is not None else None)


def build(tracker_key, config=None, device="cuda", amp=True):
    """Return (UnifiedTracker, config_string)."""
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    if tracker_key not in KEYS:
        raise SystemExit("unknown tracker %r; this repo has: %s"
                         % (tracker_key, ", ".join(sorted(KEYS))))

    import cascade_profiles
    import cascade_infer
    # The engine replaces ONLY the light branch's forward pass. SAMURAI stays on
    # torch: it carries a memory bank that grows every frame, so its input shape
    # is never fixed and TensorRT cannot plan for it. It also runs only when the
    # light tracker has lost the target (CASCADE_WARM_EVERY=0), so it is not on
    # the hot path anyway.
    profile_key, use_engine, precision = _split_key(tracker_key)
    variant, _ = cascade_profiles.apply_profile(profile_key)
    impl = cascade_infer.build(device=device, light_variant=variant,
                               light_engine=use_engine, engine_precision=precision)
    cascade_profiles.assert_runtime_profile(impl, profile_key)
    return (UnifiedTracker(impl),
            "%s (%s)" % (tracker_key, cascade_profiles.profile_summary(profile_key)))
