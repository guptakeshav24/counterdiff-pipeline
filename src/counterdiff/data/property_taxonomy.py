"""Map each supported CompBench task to one of the five properties.
Tasks outside this mapping have no matching property.
"""

from __future__ import annotations

from counterdiff.types import Property

TASK_TO_PROPERTY: dict[str, Property] = {
    "add": Property.EXISTENCE,
    "remove": Property.EXISTENCE,
    "replace": Property.REPLACEMENT,
    "location": Property.LOCATION,
    "view": Property.VIEWPOINT,
    "action": Property.ACTION,
}

EXCLUDED_TASKS: set[str] = {
    "implicit_reasoning",
    "multi_object_add",
    "multi_object_remove",
}

EXPECTED_PROPERTY_ROW_COUNTS: dict[Property, int] = {
    Property.EXISTENCE: 2313,
    Property.REPLACEMENT: 152,
    Property.LOCATION: 73,
    Property.VIEWPOINT: 34,
    Property.ACTION: 89,
}


def task_to_property(task: str) -> Property | None:
    return TASK_TO_PROPERTY.get(task)
