import pytest

from typing_stubs_generation.types_conversion import (
    replace_template_parameters_with_placeholders,
)


@pytest.mark.parametrize("typename", ["vector<int", "vector<int>>"])
def test_unbalanced_template_brackets_are_rejected(typename):
    with pytest.raises(ValueError, match="ill-formed"):
        replace_template_parameters_with_placeholders(typename)


def test_nested_template_placeholders_are_preserved():
    assert replace_template_parameters_with_placeholders("vector<Point<int>>") == (
        "vector<{}>", ("Point<int>",)
    )
