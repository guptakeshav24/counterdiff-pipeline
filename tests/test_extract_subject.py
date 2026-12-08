from counterdiff.checkers._detection import extract_subject


def test_stops_before_trailing_preposition():
    assert extract_subject("Replace the pink object in the upper left corner with a small blue seashell.") == (
        "pink object"
    )


def test_stops_before_swap_for():
    assert extract_subject("swap the lamp for a potted plant") == "lamp"


def test_known_weak_spot_still_documented_behavior():
    # The first matching noun phrase may name the wrong subject.
    # This test records that known limitation; it does not fix it.
    assert extract_subject("shift the position of the man") == "position"
