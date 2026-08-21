"""Live cascade: fast LoRAT + full-frame SAMURAI rescuer (b224_samurai, l224_samurai).

Normally only LoRAT produces output. If its confidence stays below the lost
threshold for CASCADE_PATIENCE consecutive frames, the heavy tracker is woken up.
The heavy box is then used in two distinct senses:

1. A candidate that passes the score + distance + size gates may be this frame's
   PROVISIONAL output. It does not touch LoRAT's state.
2. For a PERMANENT handover the candidate must show the same target for
   CASCADE_CONFIRM consecutive heavy frames; only then is LoRAT aimed at that
   position, and the next LoRAT result independently verifies the candidate with
   its own confidence. If that verification fails, the search centre is rolled
   back to the last safe motion estimate.

That separation is what keeps "accept SAMURAI's box instantly" (which poisons
LoRAT for the rest of the sequence when SAMURAI is wrong) apart from "reject
every rescue too strictly". On a fully black / single-colour sensor dropout both
models are skipped so neither state is polluted, and the track coasts on the last
safe motion. The B/L benchmark profiles turn periodic SAMURAI warm-up off so a
healthy LoRAT stream is never interrupted by synchronous 60 ms spikes; the heavy
model runs on real loss only.

Ported from the reference implementation (defneyildirim00/b224-samurai-udp,
tracker_lib/adapters/cascade_adapter.py). Two things differ on this Jetson:

  * The reference LoRAT adapter disables the math SDPA backend and asks for
    flash/mem-efficient instead. This box's torch is built WITHOUT flash and
    mem-efficient attention, so math is the only kernel available and disabling
    it would break LoRAT outright — lorat_infer.py therefore leaves the backend
    flags alone, and `_with_math_sdp` below is a no-op here that is kept for
    fidelity with the Windows path.
  * CASCADE_HEAVY_KF>1 (keyframe + Kalman coasting for the heavy model) needs the
    reference repo's motion.py, which is not ported; the benchmark profiles all
    use CASCADE_HEAVY_KF=1, and asking for more raises.

Main env vars: CASCADE_LIGHT, CASCADE_HEAVY, CASCADE_MOTION, CASCADE_LOST (0.25),
CASCADE_RECOVER (0.55), CASCADE_RELOCK (0.5), CASCADE_PATIENCE (3),
CASCADE_CONFIRM (3), CASCADE_WARM_EVERY. See cascade_profiles.py.
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))

# profile light-variant name -> tracker_api key
_LIGHT_KEYS = {"B-224": "lorat_b224", "L-224": "lorat_l224",
               "B-378": "lorat_b378", "L-378": "lorat_l378"}


class _LightLoRAT:
    """LoRAT behind the cascade's init/step/aim contract, boxes in [x,y,w,h].

    lorat_infer.LoRATTracker speaks xyxy and returns (box, conf); the cascade
    speaks xywh and expects (box, conf, extra), plus aim() to relocate the search
    region. `variant` is the profile identity the runtime assertion checks.
    """

    def __init__(self, variant, device="cuda", motion=False,
                 engine=False, engine_precision="fp16"):
        if _HERE not in sys.path:
            sys.path.insert(0, _HERE)
        from lorat_infer import LoRATTracker
        from tracker_api import _lorat_weight_path

        key = _LIGHT_KEYS.get(variant)
        if key is None:
            raise ValueError(f"unknown light variant {variant!r}; choose {list(_LIGHT_KEYS)}")
        wp = _lorat_weight_path(key)
        if wp is None:
            raise FileNotFoundError(
                f"no LoRAT weights for {key} under weights/lorat/ — the cascade would "
                "run a random head")
        # `variant` stays the profile identity ("B-224") that assert_runtime_profile
        # checks; LoRATTracker itself is keyed by the tracker_api name ("lorat_b224").
        self.variant = variant
        # engine=True swaps LoRAT's forward for the TensorRT engine (trt_lorat.py)
        # and skips building the torch model entirely. Everything else in the
        # light branch — SiamFC cropping, the mask, the box post-process — is the
        # same code either way, so the cascade's contract does not change.
        self.engine = engine
        self.impl = LoRATTracker(key, weight_path=wp, device=device, motion=motion,
                                 engine=engine, engine_precision=engine_precision)

    @staticmethod
    def _to_xyxy(b):
        x, y, w, h = (float(v) for v in b)
        return np.array([x, y, x + w, y + h], dtype=np.float64)

    def init(self, rgb, bbox):
        self.impl.initialize(rgb, self._to_xyxy(bbox))

    def step(self, rgb):
        xyxy, conf = self.impl.track(rgb)
        x1, y1, x2, y2 = (float(v) for v in xyxy)
        return [x1, y1, x2 - x1, y2 - y1], float(conf), {}

    def aim(self, bbox):
        self.impl.aim(self._to_xyxy(bbox))


def build(device="auto", light_variant=None, light_engine=False,
          engine_precision="fp16"):
    """Build the cascade. Call cascade_profiles.apply_profile(key) FIRST — every
    setting is read from the environment, exactly like the reference repo."""
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)

    light_name = os.environ.get("CASCADE_LIGHT", "lorat_b224")
    heavy_name = os.environ.get("CASCADE_HEAVY", "samurai")
    if heavy_name != "samurai":
        raise ValueError(f"only CASCADE_HEAVY=samurai is ported here, got {heavy_name!r}")
    if os.environ.get("CASCADE_MOTION", "0") != "0":
        os.environ["LORAT_MOTION"] = "1"          # EMA motion prior in the light tracker
        motion = True
    else:
        os.environ.pop("LORAT_MOTION", None)      # a stale outer env must not change results
        motion = False

    if light_variant is None:
        inverse = {v: k for k, v in _LIGHT_KEYS.items()}
        light_variant = inverse.get(light_name) or os.environ.get("LORAT_VARIANT", "B-224")

    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # CRITICAL ORDER: HEAVY (SAM 2) first, LoRAT second. Building SAM 2 mutates
    # global torch state (TF32/cuDNN flags); if LoRAT is built FIRST, borderline
    # sequences (car13, tiny target) go numerically bad and collapse (0.003).
    # Building heavy first means LoRAT is constructed in that final state, which is
    # consistent (car13 back to 0.76).
    import samurai_infer
    heavy = samurai_infer.build(device=device)
    light = _LightLoRAT(light_variant, device=device, motion=motion,
                       engine=light_engine, engine_precision=engine_precision)
    return _Cascade(light, heavy)


class _Cascade:
    def __init__(self, light, heavy):
        self.light = light
        self.heavy = heavy
        self.lost = float(os.environ.get("CASCADE_LOST", "0.25"))
        self.relock = float(os.environ.get("CASCADE_RELOCK", "0.5"))
        self.recover = float(os.environ.get("CASCADE_RECOVER", "0.55"))
        self.sticky_recovery = os.environ.get("CASCADE_STICKY_RECOVERY", "0") not in ("", "0")
        self.provisional_out = os.environ.get("CASCADE_PROVISIONAL_OUTPUT", "0") not in ("", "0")
        self.lowconf_output = os.environ.get("CASCADE_LOWCONF_OUTPUT", "1") not in ("", "0")
        self.lazy = os.environ.get("CASCADE_EAGER") is None      # default: lazy (cheap)
        self.hkf = max(1, int(os.environ.get("CASCADE_HEAVY_KF", "1")))
        self._use_gmc = os.environ.get("CASCADE_HEAVY_GMC") is not None
        if self.hkf > 1 or self._use_gmc:
            raise NotImplementedError(
                "CASCADE_HEAVY_KF>1 / CASCADE_HEAVY_GMC need the reference repo's motion.py "
                "(NSAKalman, GMC), which is not ported to sot_benchmark. The benchmark "
                "profiles use CASCADE_HEAVY_KF=1 and no GMC.")
        self._hmot = None
        self._hgmc = None
        self._hsince = 0
        self.n_rescue = 0      # frames where the heavy model was consulted
        self.n_relock = 0      # frames where heavy found the target and aimed LoRAT at it
        self.n_reject = 0      # heavy box rejected by the DISTANCE gate (wrong-lock guard)
        self._lost = False
        # HANDBACK DISTANCE GATE: the further the heavy box is from the last safe
        # position, the more suspicious it is. During a short loss (target is probably
        # still nearby) a far jump means the heavy model locked onto the wrong thing ->
        # REJECT (car13: on a tiny target SAMURAI locked a wrong object and poisoned
        # LoRAT). The gate grows with loss duration (car14: the target really can leave
        # and re-enter far away -> a far jump becomes LEGITIMATE).
        self._jump_base = float(os.environ.get("CASCADE_JUMP_BASE", "3.0"))   # x target size
        self._jump_grow = float(os.environ.get("CASCADE_JUMP_GROW", "1.0"))   # per lost frame
        # SIZE GATE: reject a heavy box whose area is wildly different from the last
        # safe one. On a tiny target (bike3, 10x17 px) the SAM 2 mask spreads over the
        # whole bicycle+rider and returns a HUGE box which the distance gate happily
        # passed -> LoRAT was aimed at the wrong box and poisoned (bike3 0.77 -> 0.20).
        # A real target does not grow and shrink 3x within a few frames.
        self._size_max = float(os.environ.get("CASCADE_SIZE_MAX", "3.0"))
        self._last_good_c = None
        self._last_good_wh = None
        self._lost_frames = 0
        # VELOCITY TRACKING: if the distance gate measured from a FIXED last position,
        # a target moving faster than its own size (v > s) would exceed the gate
        # permanently -> even a CORRECT heavy box is rejected forever (the gate grows by
        # one size per frame while the target escapes by v). So the gate is measured
        # from the PREDICTED position (last + velocity x elapsed), not the last one.
        self._vel = [0.0, 0.0]
        self._vel_ema = float(os.environ.get("CASCADE_VEL_EMA", "0.7"))
        # PATIENCE (debounce): LoRAT's confidence can dip for 1-2 frames and recover
        # immediately -> calling heavy right then costs ~60 ms and dropped frames for
        # nothing. Heavy only enters after >=PATIENCE CONSECUTIVE lost frames, which
        # gives LoRAT a chance to recover on short dips.
        self.patience = max(1, int(os.environ.get("CASCADE_PATIENCE", "3")))
        self.n_skip_grace = 0  # diagnostic: lost frames where patience skipped heavy
        # TEMPORAL CONFIRMATION (CASCADE_CONFIRM): handing over to the heavy box
        # immediately is DANGEROUS -- aim() steers the light tracker PERMANENTLY, so if
        # heavy is wrong at that moment the light tracker is poisoned for life and the
        # sequence collapses. Measured: bike3 swung between 0.192 and 0.758 run to run
        # (baseline b224 is bit-exact 0.761 on the same sequence) -> one wrong handover
        # equals collapse. Handover now requires the heavy model to show the SAME target
        # for N consecutive frames; until then the light box is used (no poisoning, at
        # worst the rescue is delayed by N frames).
        self.confirm = max(1, int(os.environ.get("CASCADE_CONFIRM", "3")))
        # WARM STANDBY (CASCADE_WARM_EVERY, 0=off): SAM 2's rescue power comes from its
        # MEMORY. In lazy mode heavy is only called while lost (car13_black20: 14 times
        # in 415 frames) -> its memory is EMPTY -> when called it has never seen the
        # scene and cannot recover (model IoU 0.392). EAGER (every frame) fills memory
        # and the potential jumps to 0.739 BUT costs 64.8 ms -> half the frames drop and
        # live falls to 0.309. MIDDLE GROUND: run heavy every N frames (output unused,
        # only MEMORY is fed) -> memory stays alive at 1/N of the cost.
        # MEASURED (car13_black20; no-blackout baseline 0.737): lazy(off) 0.390 |
        # warm8 0.681 | warm16 0.716 | warm24 0.720 | warm32 **0.730** ~= full rescue.
        # On normal (no blackout) data warm32 costs nothing: car13 0.753->0.742,
        # boat1 0.916->0.915, car4 0.865->0.863. SPARSER IS BETTER: feeding memory once
        # a second is enough and the latency penalty shrinks.
        # Still, the B/L SAMURAI benchmark profiles set this to 0: in a real PTS stream
        # a single 60 ms warm spike can push LoRAT off a delicate target; heavy runs on
        # actual loss instead.
        self.warm_every = max(0, int(os.environ.get("CASCADE_WARM_EVERY", "0")))
        # CASCADE_WARM_FIRST (0=unlimited): feed memory only during the first N frames.
        # SAM 2's memory is a 7-SLOT SLIDING WINDOW (num_maskmem=7: 1 init + last 6),
        # so early warming is OVERWRITTEN by later frames and is useless for a late
        # loss. This flag exists to PROVE that.
        self.warm_first = max(0, int(os.environ.get("CASCADE_WARM_FIRST", "0")))
        self._frame_no = 0
        self.n_warm = 0        # diagnostic: heavy frames run only to feed memory
        self._hb_prev = None   # heavy's previous candidate box
        self._hb_streak = 0    # how many frames it has been consistent
        self.n_unconfirmed = 0  # diagnostic: candidates not handed over (unconfirmed)
        # A heavy candidate may be this frame's OUTPUT immediately (state untouched);
        # the permanent aim into LoRAT waits for temporal confirmation, and the next
        # LoRAT result is the independent hand-back test.
        self._handoff_pending = False
        self._handoff_box = None
        self._light_prev = None
        self._light_streak = 0
        self._low_streak = 0
        self._last_good_box = None
        self.n_provisional = 0
        self.n_lowconf_output = 0
        self.n_light_recover = 0
        self.n_handoff_fail = 0
        self._handoff_retry = max(1, int(os.environ.get("CASCADE_HANDOFF_RETRY", "6")))
        self._aim_cooldown = 0
        # Do not pollute either model's state/memory on a fully black / single-colour
        # sensor dropout.
        self._blank_mean = float(os.environ.get("CASCADE_BLANK_MEAN", "3.0"))
        self._blank_std = float(os.environ.get("CASCADE_BLANK_STD", "2.0"))
        self.n_blank = 0
        self._recovering_blank = False

    def _same_target(self, a, b):
        """Do two heavy candidate boxes point at the SAME target? (centre distance
        smaller than the target size) Used for temporal confirmation: one-off wrong
        locks are inconsistent, the real target is consistent."""
        acx, acy = a[0] + a[2] / 2.0, a[1] + a[3] / 2.0
        bcx, bcy = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
        d = ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5
        if not self.sticky_recovery:
            # B-224 conservative profile: the tight consistency gate that fixed the
            # regression.
            return d <= max(8.0, max(a[2], a[3]))
        aa = max(1.0, float(a[2]) * float(a[3]))
        ab = max(1.0, float(b[2]) * float(b[3]))
        size_ratio = max(aa / ab, ab / aa)
        # A heavy step can take ~60 ms, so source frames may be skipped between two
        # observations.
        return d <= max(10.0, 2.0 * max(a[2], a[3], b[2], b[3])) and size_ratio <= 4.0

    def _accept_jump(self, hb):
        """Is the heavy box (hb=[x,y,w,h]) at a plausible distance from the last safe
        position? The gate grows with loss duration -> a far wrong lock is rejected
        early, a far legitimate re-entry is accepted late."""
        if self._last_good_c is None:
            return True
        # 1) SIZE: the heavy box must be comparable to the last safe area (SAM 2 giant
        #    mask guard).
        if self._last_good_wh:
            lw, lh = self._last_good_wh
            a_new = max(1.0, float(hb[2]) * float(hb[3]))
            a_old = max(1.0, float(lw) * float(lh))
            r = a_new / a_old
            # Over a long loss the target may re-enter at a different scale: tight
            # early, loose over time.
            size_max = self._size_max
            if self.sticky_recovery:
                size_max = min(12.0, self._size_max * (1.0 + 0.08 * self._lost_frames))
            if r > size_max or r < 1.0 / size_max:
                return False
        # 2) DISTANCE: measured against TWO centres, the NEARER one counts:
        #    (a) last safe position -> right reference if the target stopped or turned
        #    (b) prediction: last + velocity x loss duration -> right reference for a
        #        fast, straight-moving target
        #    Why both: with only (a), a target faster than its own size exceeds the gate
        #    permanently (correct heavy boxes rejected); with only (b), a target that
        #    turns during a blackout makes the prediction drift and correct boxes get
        #    rejected (measured: car11 +0.229 but car12 -0.37, bike3 -0.35).
        cx, cy = hb[0] + hb[2] / 2.0, hb[1] + hb[3] / 2.0
        d_last = ((cx - self._last_good_c[0]) ** 2 + (cy - self._last_good_c[1]) ** 2) ** 0.5
        px = self._last_good_c[0] + self._vel[0] * self._lost_frames
        py = self._last_good_c[1] + self._vel[1] * self._lost_frames
        d_pred = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
        dist = min(d_last, d_pred)
        scale = max(self._last_good_wh) if self._last_good_wh else 30.0
        max_jump = scale * (self._jump_base + self._jump_grow * self._lost_frames)
        return dist <= max_jump

    def init(self, rgb, box):
        self.light.init(rgb, box)
        self._heavy_init(rgb, box)
        # The same adapter instance is reused across sequences in a benchmark. If frame
        # or counter state leaks, the warm-up phase depends on sequence order and the
        # same sequence behaves differently alone vs in a full run. Reset the cascade
        # state as completely as the model state.
        self._frame_no = 0
        self.n_rescue = 0
        self.n_relock = 0
        self.n_reject = 0
        self.n_skip_grace = 0
        self.n_warm = 0
        self.n_unconfirmed = 0
        self.n_provisional = 0
        self.n_lowconf_output = 0
        self.n_light_recover = 0
        self.n_handoff_fail = 0
        self.n_blank = 0
        self._last_good_c = [box[0] + box[2] / 2.0, box[1] + box[3] / 2.0]
        self._last_good_wh = [box[2], box[3]]
        self._last_good_box = [float(v) for v in box]
        self._lost_frames = 0
        self._hb_prev = None
        self._hb_streak = 0
        self._lost = False          # no state leaking between sequences
        self._handoff_pending = False
        self._handoff_box = None
        self._light_prev = None
        self._light_streak = 0
        self._low_streak = 0
        self._aim_cooldown = 0
        self._vel = [0.0, 0.0]
        self._recovering_blank = False

    def aim(self, box):
        if hasattr(self.light, "aim"):
            self.light.aim(box)

    def _with_math_sdp(self, fn, *args):
        """The reference (Windows) path disables math SDPA globally for LoRAT and has
        to re-enable it for SAM 2, whose head_dim>128 needs the math fallback. On this
        Jetson math is the only available kernel and is already on, so this is a
        no-op kept for fidelity."""
        try:
            import torch
        except Exception:
            return fn(*args)
        if not torch.cuda.is_available():
            return fn(*args)
        old = torch.backends.cuda.math_sdp_enabled()
        torch.backends.cuda.enable_math_sdp(True)
        try:
            return fn(*args)
        finally:
            torch.backends.cuda.enable_math_sdp(old)

    def _heavy_init(self, rgb, box):
        return self._with_math_sdp(self.heavy.init, rgb, box)

    def _heavy_step(self, rgb):
        return self._with_math_sdp(self.heavy.step, rgb)

    def _is_blank(self, rgb):
        s = np.asarray(rgb)[::16, ::16]
        return bool(s.size and float(s.mean()) <= self._blank_mean and
                    float(s.std()) <= self._blank_std)

    def _coast_box(self, rgb):
        if self._last_good_c is None or self._last_good_wh is None:
            return list(self._last_good_box) if self._last_good_box is not None else None
        w, h = float(self._last_good_wh[0]), float(self._last_good_wh[1])
        cx = self._last_good_c[0] + self._vel[0] * self._lost_frames
        cy = self._last_good_c[1] + self._vel[1] * self._lost_frames
        H, W = rgb.shape[:2]
        w, h = min(w, float(W)), min(h, float(H))
        x = min(max(0.0, cx - w / 2.0), max(0.0, W - w))
        y = min(max(0.0, cy - h / 2.0), max(0.0, H - h))
        return [x, y, w, h]

    def _update_good(self, box):
        nc = [box[0] + box[2] / 2.0, box[1] + box[3] / 2.0]
        if self._last_good_c is not None:
            e = self._vel_ema
            self._vel = [e * self._vel[0] + (1 - e) * (nc[0] - self._last_good_c[0]),
                         e * self._vel[1] + (1 - e) * (nc[1] - self._last_good_c[1])]
        self._last_good_c = nc
        self._last_good_wh = [float(box[2]), float(box[3])]
        self._last_good_box = [float(v) for v in box]
        self._lost_frames = 0
        self._recovering_blank = False

    def _clear_candidates(self):
        self._hb_prev = None
        self._hb_streak = 0
        self._light_prev = None
        self._light_streak = 0
        self._handoff_pending = False
        self._handoff_box = None

    def _heavy_box(self, rgb):
        """Get a box from the heavy model. Returns (box[x,y,w,h], score|None)."""
        hb, hc, _ = self._heavy_step(rgb)
        return hb, hc

    def step(self, rgb):
        self._frame_no += 1

        # No observation: skip both models so neither state nor memory is polluted by a
        # black frame. Coast on the last safe motion and, once the image returns,
        # continue in verified-recovery mode.
        if self._is_blank(rgb):
            self.n_blank += 1
            self._lost = True
            self._recovering_blank = True
            self._low_streak = self.patience
            self._lost_frames += 1
            self._hb_prev = None
            self._hb_streak = 0
            self._handoff_pending = False
            self._handoff_box = None
            return self._coast_box(rgb), 0.0, {"status": "blank_coast"}

        # While recovering, keep LoRAT's centre on the motion estimate. If a confirmed
        # SAMURAI aim happened on the previous frame, do not overwrite it -- wait for
        # LoRAT to verify that candidate independently.
        if self._lost:
            self._lost_frames += 1
            if self.sticky_recovery and not self._handoff_pending:
                cb0 = self._coast_box(rgb)
                if cb0 is not None:
                    self.aim(cb0)

        lb, lc, _ = self.light.step(rgb)
        lc = 0.0 if lc is None else float(lc)

        # In the conservative profile (B-224) return to LoRAT the moment confidence is
        # back. Do not disturb B-224's strong normal tracking with needless SAMURAI
        # calls. The aggressive L-224 profile asks for independent confirmation instead.
        if self._lost and (not self.sticky_recovery) and (not self._recovering_blank) \
                and lc >= self.lost and lb is not None:
            self._update_good(lb)
            self._lost = False
            self._low_streak = 0
            self._clear_candidates()
            return lb, lc, {"status": "light_fast_recover"}

        # NORMAL MODE: a confident LoRAT is the sole authority. SAMURAI only does sparse
        # memory warming.
        if (not self._lost) and lc >= self.lost and lb is not None and self.lazy:
            self._update_good(lb)
            self._low_streak = 0
            self._clear_candidates()
            if self.warm_every and (self._frame_no % self.warm_every == 0) \
                    and (not self.warm_first or self._frame_no <= self.warm_first):
                try:
                    self._heavy_step(rgb)
                    self.n_warm += 1
                except Exception:
                    pass
            return lb, lc, {}

        # Do not call SAMURAI on short confidence dips; give LoRAT a chance to recover.
        if not self._lost:
            if lc < self.lost or lb is None:
                self._low_streak += 1
                self._lost_frames += 1
            else:
                self._low_streak = 0
            if self._low_streak < self.patience:
                self.n_skip_grace += 1
                return lb, lc, {}
            self._lost = True

        # The LoRAT result after a confirmed SAMURAI aim IS the hand-back test.
        handoff_failed = False
        if self._handoff_pending:
            if lb is not None and lc >= self.recover and self._same_target(lb, self._handoff_box):
                self._update_good(lb)
                self._lost = False
                self._low_streak = 0
                self.n_light_recover += 1
                self._clear_candidates()
                return lb, lc, {"status": "light_verified"}
            self.n_handoff_fail += 1
            self._handoff_pending = False
            self._aim_cooldown = self._handoff_retry
            handoff_failed = True
            # A wrong SAMURAI aim moved LoRAT's search centre. Without touching the
            # template, roll the centre back to the last safe motion estimate; also
            # block that same wrong box from being accepted two frames later through
            # the generic light-recovery path.
            cb_fail = self._coast_box(rgb)
            if cb_fail is not None:
                self.aim(cb_fail)

        # If LoRAT came back on its own, return to normal mode after two consistent
        # high-confidence frames.
        light_valid = (not handoff_failed) and lb is not None and lc >= self.recover \
            and self._accept_jump(lb)
        if light_valid:
            if self._light_prev is not None and self._same_target(self._light_prev, lb):
                self._light_streak += 1
            else:
                self._light_streak = 1
            self._light_prev = [float(v) for v in lb]
            if self._light_streak >= 2:
                self._update_good(lb)
                self._lost = False
                self._low_streak = 0
                self.n_light_recover += 1
                self._clear_candidates()
                return lb, lc, {"status": "light_recovered"}
        else:
            self._light_prev = None
            self._light_streak = 0

        hb, hc = self._heavy_box(rgb)
        self.n_rescue += 1
        heavy_score_ok = hb is not None and (hc is None or float(hc) >= self.relock)
        heavy_geom_ok = bool(heavy_score_ok and self._accept_jump(hb))

        if heavy_geom_ok:
            confirmed_now = False
            if self._aim_cooldown > 0:
                self._aim_cooldown -= 1
            if self._hb_prev is not None and self._same_target(self._hb_prev, hb):
                self._hb_streak += 1
            else:
                self._hb_streak = 1
            self._hb_prev = [float(v) for v in hb]

            # A provisional heavy output does not touch state. A correct re-detection
            # earns IoU from its very first frame; a single wrong candidate cannot
            # poison LoRAT and affects at most one output.
            self.n_provisional += 1
            if self._hb_streak >= self.confirm and self._aim_cooldown <= 0:
                confirmed_now = True
                self.aim(hb)
                self.n_relock += 1
                # Same safe handover for B and L: aim LoRAT at SAMURAI's candidate, but
                # only return to normal mode once the NEXT LoRAT result verifies it
                # independently. Even a distractor that is consistent for N frames
                # cannot permanently poison the cascade state this way.
                self._handoff_pending = True
                self._handoff_box = [float(v) for v in hb]
                self._hb_prev = None
                self._hb_streak = 0
            else:
                self.n_unconfirmed += 1
            if self.provisional_out or confirmed_now:
                return hb, (0.0 if hc is None else float(hc)), {"status": "heavy_provisional"}
            # B-224 conservative: do not even display a heavy box we do not yet trust
            # enough to hand over.
            return lb, lc, {"status": "heavy_unconfirmed"}

        if hb is not None and heavy_score_ok:
            self.n_reject += 1
        # Even below the native predicted-IoU*object-presence threshold, a geometrically
        # plausible box can be used FOR THIS FRAME, but is never aimed at. That way a
        # weak but correct rescue still earns output without poisoning LoRAT's state.
        if hb is not None and (not heavy_score_ok) and self.lowconf_output and self._accept_jump(hb):
            self.n_lowconf_output += 1
            return hb, max(0.0 if hc is None else float(hc), lc), {"status": "heavy_lowconf_output"}
        self._hb_prev = None
        self._hb_streak = 0

        # A low-confidence heavy box is NEVER accepted directly. Use a strong/plausible
        # LoRAT candidate provisionally if there is one; otherwise coast on the motion
        # estimate and keep LoRAT's centre there.
        if light_valid:
            return lb, lc, {"status": "light_provisional"}
        if not self.sticky_recovery:
            return lb, lc, {"status": "light_fallback"}
        cb = self._coast_box(rgb)
        if cb is not None:
            self.aim(cb)
            return cb, lc, {"status": "motion_coast"}
        return lb, lc, {"status": "lost"}
