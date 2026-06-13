"""测试 recursive_merge 和 UNSET"""
from my_mini_swe.utils.serialize import recursive_merge, UNSET


def test_basic_merge():
    assert recursive_merge({"a": 1}, {"b": 2}) == {"a": 1, "b": 2}


def test_override():
    assert recursive_merge({"a": 1}, {"a": 2}) == {"a": 2}


def test_nested_merge():
    assert recursive_merge({"a": {"b": 1}}, {"a": {"c": 2}}) == {"a": {"b": 1, "c": 2}}


def test_unset_skip():
    assert recursive_merge({"a": 1, "b": 2}, {"a": UNSET, "b": 3}) == {"a": 1, "b": 3}


def test_none_skip():
    assert recursive_merge({"a": 1}, None, {"b": 2}) == {"a": 1, "b": 2}


def test_empty():
    assert recursive_merge() == {}


def test_three_way_merge():
    result = recursive_merge(
        {"a": 1, "b": {"x": 1, "y": 2}},
        {"b": {"y": 3}},
        {"b": {"z": 4}},
    )
    assert result == {"a": 1, "b": {"x": 1, "y": 3, "z": 4}}