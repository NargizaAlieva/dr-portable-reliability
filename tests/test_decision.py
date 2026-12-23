import pytest

from app.decision import Decision, Reason, Result, Thresholds, decide

THRESHOLDS = Thresholds(dr=0.0, quality=0.0)
HIGH, LOW = 1.0, -1.0

@pytest.mark.parametrize(
    "dr_score, quality_score, attempt, decision, reason",
    [
        (HIGH, LOW, 1, Decision.REFER, Reason.SIGNS_FOUND),
        (HIGH, HIGH, 1, Decision.REFER, Reason.SIGNS_FOUND),
        (HIGH, HIGH, 2, Decision.REFER, Reason.SIGNS_FOUND),
        (LOW, HIGH, 1, Decision.RETAKE, Reason.BAD_QUALITY),
        (LOW, HIGH, 2, Decision.REFER, Reason.STILL_BAD_QUALITY),
        (LOW, HIGH, 3, Decision.REFER, Reason.STILL_BAD_QUALITY),
        (LOW, LOW, 1, Decision.NO_REFERRAL, Reason.NO_SIGNS_FOUND),
        (LOW, LOW, 2, Decision.NO_REFERRAL, Reason.NO_SIGNS_FOUND),
    ],
)
def test_decision_table(dr_score, quality_score, attempt, decision, reason):
    assert decide(dr_score, quality_score, THRESHOLDS, attempt) == Result(decision, reason)

def test_dr_score_equal_to_threshold_is_referred():
    assert decide(0.0, LOW, THRESHOLDS).decision == Decision.REFER

def test_quality_score_equal_to_threshold_is_retaken():
    assert decide(LOW, 0.0, THRESHOLDS).decision == Decision.RETAKE

def test_each_camera_uses_its_own_threshold():
    tabletop = Thresholds(dr=0.2, quality=0.0)
    portable = Thresholds(dr=-3.8, quality=0.0)
    score = -2.0

    assert decide(score, LOW, tabletop).decision == Decision.NO_REFERRAL
    assert decide(score, LOW, portable).decision == Decision.REFER

@pytest.mark.parametrize("bad_number", [float("nan"), float("inf")])
def test_broken_numbers_never_give_a_decision(bad_number):
    with pytest.raises(ValueError):
        decide(bad_number, LOW, THRESHOLDS)
    with pytest.raises(ValueError):
        decide(LOW, bad_number, THRESHOLDS)
    with pytest.raises(ValueError):
        decide(LOW, LOW, Thresholds(dr=bad_number, quality=0.0))

def test_attempt_must_start_from_one():
    with pytest.raises(ValueError):
        decide(LOW, LOW, THRESHOLDS, attempt=0)
