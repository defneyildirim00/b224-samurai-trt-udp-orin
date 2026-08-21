"""Frozen CASCADE_* profiles for the LoRAT + SAMURAI cascade trackers.

Two different things get called "warm-up" around this cascade:

  * startup compile warm-up — a few off-stream calls before the real init, so
    CUDA/cuDNN compilation is not charged to live frames;
  * periodic SAMURAI memory feeding (CASCADE_WARM_EVERY) — an expensive heavy
    call during NORMAL tracking, which keeps SAM 2's memory bank alive.

The first is the caller's job. The second is deliberately OFF in the
benchmark-winning B-224 profile: a single 60 ms heavy step can push a realtime
stream past its frame budget and shove LoRAT off a delicate target.

B224_SAMURAI_ENV is copied verbatim from the reference implementation
(defneyildirim00/b224-samurai-udp, tracker_lib/production_profile.py, profile
"b224_samurai_benchmark_v1"), including defaults that were only implicit there,
so a stale CASCADE_* variable in the parent shell cannot change the algorithm.
"""
import os

# ---------------------------------------------------------------- B-224 (frozen)
PROFILE_NAME_B224 = "b224_samurai_benchmark_v1"
STARTUP_WARMUP_FRAMES = 5

B224_SAMURAI_ENV = {
    "CASCADE_LIGHT": "lorat_b224",
    "CASCADE_HEAVY": "samurai",
    "CASCADE_MOTION": "0",
    "CASCADE_LOST": "0.25",
    "CASCADE_RELOCK": "0.5",
    "CASCADE_RECOVER": "0.55",
    "CASCADE_STICKY_RECOVERY": "0",
    "CASCADE_PROVISIONAL_OUTPUT": "0",
    "CASCADE_LOWCONF_OUTPUT": "1",
    "CASCADE_PATIENCE": "3",
    "CASCADE_CONFIRM": "3",
    "CASCADE_WARM_EVERY": "0",
    "CASCADE_WARM_FIRST": "0",
    "CASCADE_HEAVY_KF": "1",
    "CASCADE_JUMP_BASE": "3.0",
    "CASCADE_JUMP_GROW": "1.0",
    "CASCADE_SIZE_MAX": "3.0",
    "CASCADE_VEL_EMA": "0.7",
    "CASCADE_HANDOFF_RETRY": "6",
    "CASCADE_BLANK_MEAN": "3.0",
    "CASCADE_BLANK_STD": "2.0",
}

# ---------------------------------------------------------------- L-224 (PROVISIONAL)
# The reference repo ships the B-224 profile only. cascade_infer's docstring says
# the L-224 profile is the aggressive one (independent confirmation, i.e.
# CASCADE_STICKY_RECOVERY=1, which also switches _same_target to its loose gate
# and grows the size gate with lost-frame count), but the actual tuned numbers
# live in TrackingLab and have NOT been transcribed here yet.
#
# Until they are, l224_samurai runs B-224's thresholds with light=lorat_l224 and
# announces itself as provisional, so no run gets filed as a faithful
# l224_samurai result by accident. Replace the dict below with the real profile
# and set L224_PROVISIONAL = False.
L224_PROVISIONAL = True
PROFILE_NAME_L224 = "l224_samurai_provisional"

L224_SAMURAI_ENV = dict(B224_SAMURAI_ENV, CASCADE_LIGHT="lorat_l224")

# Switches that must not leak in from a parent shell: some of them change the
# algorithm by mere PRESENCE, even when their text value is "0".
_ABSENT_KEYS = (
    "CASCADE_EAGER",
    "CASCADE_HEAVY_GMC",
    "LORAT_MOTION",
    "LORAT_MOTION_KF",
    "LORAT_KF_SOFT",
    "LORAT_KF_GATE_UPDATE",
    "LORAT_GMC",
    "LORAT_REDETECT",
    "LORAT_NO_AMP",
    "LORAT_NO_TUNE",
    "LORAT_AREA",
    "LORAT_CKPT",
    "LORAT_MAXSCALE",
    "LORAT_MAXSCALE_THR",
    "LORAT_PEN_RATIO",
    "LORAT_RD_SCORE",
    "LORAT_RD_ACCEPT",
    "LORAT_RD_GROW",
    "LORAT_RD_RATE",
)

PROFILES = {
    "b224_samurai": ("B-224", B224_SAMURAI_ENV, PROFILE_NAME_B224, False),
    "l224_samurai": ("L-224", L224_SAMURAI_ENV, PROFILE_NAME_L224, L224_PROVISIONAL),
}


def apply_profile(key):
    """Force the exact cascade profile for `key` into this process.

    Returns (light_variant, profile_name). Raises for an unknown key.
    """
    if key not in PROFILES:
        raise ValueError(f"unknown cascade profile {key!r}; choose {sorted(PROFILES)}")
    variant, env, name, provisional = PROFILES[key]
    for absent in _ABSENT_KEYS:
        os.environ.pop(absent, None)
    for k, v in env.items():
        os.environ[k] = v
    os.environ["LORAT_VARIANT"] = variant
    os.environ["SAMURAI_MODEL"] = "tiny"
    if provisional:
        print(f"[{key}] WARNING profile is PROVISIONAL ({name}): the tuned "
              f"thresholds for this variant have not been transcribed from "
              f"TrackingLab yet, so these are B-224's numbers with "
              f"light={env['CASCADE_LIGHT']}. Results are not a faithful {key} score.")
    return variant, name


def assert_runtime_profile(model, key, require_light_identity=True):
    """Fail fast if adapter defaults or caller state drifted from the profile."""
    variant, env, name, _ = PROFILES[key]
    expected = {
        "lost": float(env["CASCADE_LOST"]),
        "relock": float(env["CASCADE_RELOCK"]),
        "recover": float(env["CASCADE_RECOVER"]),
        "sticky_recovery": env["CASCADE_STICKY_RECOVERY"] not in ("", "0"),
        "provisional_out": env["CASCADE_PROVISIONAL_OUTPUT"] not in ("", "0"),
        "lowconf_output": env["CASCADE_LOWCONF_OUTPUT"] not in ("", "0"),
        "patience": int(env["CASCADE_PATIENCE"]),
        "confirm": int(env["CASCADE_CONFIRM"]),
        "warm_every": int(env["CASCADE_WARM_EVERY"]),
        "warm_first": int(env["CASCADE_WARM_FIRST"]),
        "hkf": int(env["CASCADE_HEAVY_KF"]),
    }
    errors = []
    for attr, wanted in expected.items():
        got = getattr(model, attr, None)
        if got != wanted:
            errors.append(f"{attr}={got!r} (expected {wanted!r})")
    if require_light_identity:
        got_variant = getattr(getattr(model, "light", None), "variant", None)
        if got_variant != variant:
            errors.append(f"light variant={got_variant!r} (expected {variant!r})")
    if errors:
        raise RuntimeError(f"{key} profile drift: " + "; ".join(errors))


def profile_summary(key):
    _, env, name, provisional = PROFILES[key]
    return (f"{name} | light={env['CASCADE_LIGHT']} | motion="
            f"{'on' if env['CASCADE_MOTION'] != '0' else 'off'} | periodic_sam="
            f"{'on' if env['CASCADE_WARM_EVERY'] != '0' else 'off'} | patience="
            f"{env['CASCADE_PATIENCE']} | confirm={env['CASCADE_CONFIRM']} | sticky="
            f"{'on' if env['CASCADE_STICKY_RECOVERY'] != '0' else 'off'}"
            f"{' | PROVISIONAL' if provisional else ''}")
