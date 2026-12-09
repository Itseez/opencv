import pytest

from gen2 import FuncVariant


def _variant(*names):
    arguments = [("int", name, "", []) for name in names]
    declaration = ["cv.example", "int", [], arguments, "", ""]
    return FuncVariant("cv", "", "example", declaration, False, {})


def test_duplicate_argument_names_are_rejected():
    with pytest.raises(ValueError, match="Duplicate arguments"):
        _variant("value", "value")


def test_distinct_argument_names_are_accepted():
    variant = _variant("first", "second")
    assert [arg.name for arg in variant.args] == ["first", "second"]
