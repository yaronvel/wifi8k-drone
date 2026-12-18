"""Optional second match on the current reference, after the baseline attempt.

The retry reads the same reference and current images and does not install a
reference, nominate a candidate, or touch failure counters. The caller commits
whichever single hit is selected. A usable baseline hit is kept.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from image_preprocess import Preprocess
from photometric import PhotoNorm

# Same gates the tracker already uses before it searches history.
_DETERIORATE_INLIERS = 20
_MIN_COVERAGE = 0.08


class Recovery:
    def __init__(
        self,
        policy: str,
        *,
        use_clahe: bool = False,
        photo: Optional[PhotoNorm] = None,
        photo_then_clahe: bool = False,
        clahe_with_photo: bool = False,
    ):
        policy = str(policy or "none").strip().lower()
        self.policy = policy
        self.use_clahe = bool(use_clahe)
        self.photo = photo if photo is not None and photo.method != "none" else None
        self.photo_then_clahe = bool(photo_then_clahe)
        self.clahe_with_photo = bool(clahe_with_photo)
        self.clahe = Preprocess("clahe", "detection_only", clip=1.2, tile=8)
        self.last = None

    @property
    def key(self) -> str:
        parts = [self.policy or "none"]
        if self.photo is not None:
            parts.append(self.photo.key)
        if self.use_clahe:
            parts.append("clahe")
        if self.photo_then_clahe:
            parts.append("then_clahe")
        if self.clahe_with_photo:
            parts.append("clahe_photo")
        return "+".join(parts)

    def consider(self, tracker, hit, cur, deadline, cand_log, breakdown, method):
        """Return (hit, method, extra_attempts). Tracker reference state is unchanged."""
        self.last = None
        ref = tracker.current_ref_gray
        reason = self._trigger(tracker, hit, ref, cur)
        if reason is None or ref is None:
            return hit, method, 0
        matcher = tracker.matcher
        saved_photo = getattr(matcher, "_photo", None)
        saved_prep = getattr(matcher, "_prep", None)
        base_usable = tracker._hit_usable(hit)
        chosen = hit
        chosen_name = "baseline"
        extra = 0
        tried = []
        t_extra = 0.0
        if self.photo_then_clahe and self.use_clahe and self.photo is not None:
            steps = [
                ("photo", self.photo, saved_prep),
                ("clahe", self.photo if self.clahe_with_photo else None, self.clahe),
            ]
        elif self.use_clahe and self.photo is not None:
            steps = [("both", self.photo, self.clahe)]
        elif self.use_clahe:
            steps = [("clahe", None, self.clahe)]
        elif self.photo is not None:
            steps = [("photo", self.photo, saved_prep)]
        else:
            return hit, method, 0
        try:
            for name, photo, prep in steps:
                if chosen_name != "baseline" and tracker._hit_usable(chosen):
                    break
                matcher._photo = photo
                matcher._prep = prep
                import time
                t0 = time.perf_counter()
                h2, n = tracker._try_match(
                    ref,
                    cur,
                    allow_wide=False,
                    ref_id=int(tracker.current_ref_id),
                    method=f"recovery_{name}",
                    budget_deadline=deadline,
                    cand_log=cand_log,
                    breakdown=breakdown,
                    breakdown_key="recovery_ms",
                )
                t_extra += (time.perf_counter() - t0) * 1000.0
                extra += int(n)
                accepted = _accept(tracker, hit, h2, base_usable)
                tried.append(
                    {
                        "step": name,
                        "ok": bool(tracker._hit_usable(h2)),
                        "n": None if h2 is None else int(h2["n"]),
                        "reproj": None if h2 is None else float(h2["reproj"]),
                        "accepted": accepted,
                    }
                )
                if accepted:
                    chosen = h2
                    chosen_name = name
        finally:
            matcher._photo = saved_photo
            matcher._prep = saved_prep
        replaced_avoided = chosen_name != "baseline" and reason == "before_replace"
        self.last = {
            "trigger": reason,
            "baseline_ok": base_usable,
            "baseline_n": None if hit is None else int(hit["n"]),
            "selected": chosen_name,
            "recovered": chosen_name != "baseline",
            "replacement_avoided": bool(replaced_avoided and tracker._hit_usable(chosen)),
            "extra_ms": t_extra,
            "steps": tried,
        }
        if chosen_name == "baseline":
            return hit, method, extra
        # Selected hit is still a match to the current reference. Keep the
        # method name the rest of the pipeline already trusts.
        return chosen, "current_ref", extra

    def _trigger(self, tracker, hit, ref, cur) -> Optional[str]:
        if self.policy in ("", "none"):
            return None
        usable = tracker._hit_usable(hit)
        n = 0 if hit is None else int(hit["n"])
        conf = 0.0 if hit is None else float(hit["conf_track"])
        cov = 0.0 if hit is None else float(hit["coverage"])
        weak = (not usable) or n < _DETERIORATE_INLIERS or cov < _MIN_COVERAGE or conf < tracker.degraded_conf
        if self.policy == "fail_only":
            return None if usable else "fail_only"
        if self.policy == "low_inliers":
            return "low_inliers" if (not usable or n < _DETERIORATE_INLIERS) else None
        if self.policy == "low_confidence":
            return "low_confidence" if (not usable or conf < tracker.degraded_conf) else None
        if self.policy == "before_replace":
            return "before_replace" if weak else None
        if self.policy == "brightness":
            if not weak or ref is None:
                return None
            if _exposure_jump(ref, cur):
                return "brightness"
            return None
        raise ValueError(f"unknown recovery policy {self.policy!r}")


def _accept(tracker, base, alt, base_usable: bool) -> bool:
    if not tracker._hit_usable(alt):
        return False
    if not base_usable:
        return True
    # Baseline already produced a usable pose. Take the fallback only when the
    # baseline missed the inlier gate the history search would treat as weak,
    # and the fallback is not a looser geometric fit.
    if int(base["n"]) >= _DETERIORATE_INLIERS and float(base["conf_track"]) >= tracker.degraded_conf:
        return False
    if float(alt["reproj"]) > float(base["reproj"]) + 0.5:
        return False
    if int(alt["n"]) < int(base["n"]):
        return False
    return True


def _exposure_jump(ref, cur) -> bool:
    mr, mc = float(ref.mean()), float(cur.mean())
    if abs(mr - mc) >= 12.0:
        return True
    sr, sc = float(ref.std()), float(cur.std())
    if sr >= 8.0 and sc >= 1.0 and (sc / sr > 1.35 or sr / sc > 1.35):
        return True
    return False


def resolve_recovery(explicit: Optional[Recovery] = None) -> Optional[Recovery]:
    if explicit is not None:
        return None if explicit.policy in ("", "none") and not explicit.use_clahe and explicit.photo is None else explicit
    try:
        import drone_config as dcfg
    except Exception:
        return None
    policy = str(getattr(dcfg, "RECOVERY", "none") or "none")
    if policy == "none":
        return None
    return Recovery(policy, use_clahe=True)
