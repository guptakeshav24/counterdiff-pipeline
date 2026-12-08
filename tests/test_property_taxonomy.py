from collections import Counter

from counterdiff.data.property_taxonomy import (
    EXCLUDED_TASKS,
    EXPECTED_PROPERTY_ROW_COUNTS,
    task_to_property,
)
from counterdiff.types import Property

TASK_ROW_COUNTS = {
    "add": 2313,
    "remove": 0,
    "replace": 152,
    "location": 73,
    "view": 34,
    "action": 89,
}


def test_add_and_remove_map_to_existence():
    assert task_to_property("add") is Property.EXISTENCE
    assert task_to_property("remove") is Property.EXISTENCE


def test_each_property_maps_to_expected_task():
    assert task_to_property("replace") is Property.REPLACEMENT
    assert task_to_property("location") is Property.LOCATION
    assert task_to_property("view") is Property.VIEWPOINT
    assert task_to_property("action") is Property.ACTION


def test_excluded_tasks_map_to_none():
    for task in EXCLUDED_TASKS:
        assert task_to_property(task) is None


def test_table_1_counts_match_taxonomy_totals():
    counts: Counter[Property] = Counter()
    for task, count in TASK_ROW_COUNTS.items():
        prop = task_to_property(task)
        if prop is not None:
            counts[prop] += count

    assert counts == Counter(EXPECTED_PROPERTY_ROW_COUNTS)
