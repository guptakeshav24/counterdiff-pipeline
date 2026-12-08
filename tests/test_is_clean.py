from counterdiff.pair_construction.sibling import _is_clean
from counterdiff.types import CheckerResult, Property


def _result(prop: Property, changed: bool) -> CheckerResult:
    return CheckerResult(property=prop, changed=changed, confidence=1.0)


def test_replacement_is_not_discarded_for_the_existence_flip_it_causes():
    """Replacing an object can also make the original object count as missing.
    This is expected, so the existence check must not cause the pair to be rejected.
    """
    results = {
        Property.EXISTENCE: _result(Property.EXISTENCE, changed=True),
        Property.REPLACEMENT: _result(Property.REPLACEMENT, changed=True),
        Property.LOCATION: _result(Property.LOCATION, changed=False),
        Property.VIEWPOINT: _result(Property.VIEWPOINT, changed=False),
        Property.ACTION: _result(Property.ACTION, changed=False),
    }
    clean, reason = _is_clean(results, Property.REPLACEMENT)
    assert clean is True
    assert reason == ""


def test_existence_is_not_discarded_for_the_replacement_flip_it_causes():
    results = {
        Property.EXISTENCE: _result(Property.EXISTENCE, changed=True),
        Property.REPLACEMENT: _result(Property.REPLACEMENT, changed=True),
        Property.LOCATION: _result(Property.LOCATION, changed=False),
        Property.VIEWPOINT: _result(Property.VIEWPOINT, changed=False),
        Property.ACTION: _result(Property.ACTION, changed=False),
    }
    clean, reason = _is_clean(results, Property.EXISTENCE)
    assert clean is True
    assert reason == ""


def test_unrelated_side_effect_still_disqualifies():
    results = {
        Property.EXISTENCE: _result(Property.EXISTENCE, changed=True),
        Property.REPLACEMENT: _result(Property.REPLACEMENT, changed=False),
        Property.LOCATION: _result(Property.LOCATION, changed=False),
        Property.VIEWPOINT: _result(Property.VIEWPOINT, changed=False),
        Property.ACTION: _result(Property.ACTION, changed=True),
    }
    clean, reason = _is_clean(results, Property.EXISTENCE)
    assert clean is False
    assert reason == "side_effect:action"
