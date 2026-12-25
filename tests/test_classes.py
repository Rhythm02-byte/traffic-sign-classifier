from tsc.classes import CLASS_NAMES


def test_one_unique_name_per_class():
    assert len(CLASS_NAMES) == 43
    assert len(set(CLASS_NAMES)) == 43


def test_known_class_ids():
    assert CLASS_NAMES[14] == "Stop"
    assert CLASS_NAMES[42] == "End of no overtaking for trucks"
