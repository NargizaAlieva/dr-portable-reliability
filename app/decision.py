import math
from dataclasses import dataclass
from enum import StrEnum

MAX_ATTEMPTS = 2

class Decision(StrEnum):
    REFER = "refer"
    RETAKE = "retake"
    NO_REFERRAL = "no_referral"

class Reason(StrEnum):
    SIGNS_FOUND = "signs_found"
    BAD_QUALITY = "bad_quality"
    STILL_BAD_QUALITY = "still_bad_quality"
    NO_SIGNS_FOUND = "no_signs_found"

@dataclass(frozen=True)
class Thresholds:
    dr: float
    quality: float

@dataclass(frozen=True)
class Result:
    decision: Decision
    reason: Reason

def decide(dr_score: float, quality_score: float, thresholds: Thresholds, attempt: int = 1) -> Result:
    numbers = (dr_score, quality_score, thresholds.dr, thresholds.quality)
    if not all(math.isfinite(n) for n in numbers):
        raise ValueError("Scores and thresholds must be finite")
    if attempt < 1:
        raise ValueError("Attempt must be 1 or more")

    has_dr_signs = dr_score >= thresholds.dr
    is_bad_photo = quality_score >= thresholds.quality

    if has_dr_signs:
        return Result(Decision.REFER, Reason.SIGNS_FOUND)
    if is_bad_photo and attempt < MAX_ATTEMPTS:
        return Result(Decision.RETAKE, Reason.BAD_QUALITY)
    if is_bad_photo:
        return Result(Decision.REFER, Reason.STILL_BAD_QUALITY)
    return Result(Decision.NO_REFERRAL, Reason.NO_SIGNS_FOUND)
