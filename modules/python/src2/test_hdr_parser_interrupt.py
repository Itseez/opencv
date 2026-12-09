from unittest.mock import Mock

import pytest

from hdr_parser import CppHeaderParser


@pytest.mark.parametrize(
    "declaration",
    ["struct Example { int value; };", "typedef struct Example { int value; } Example;"],
)
def test_header_parser_propagates_interrupt(monkeypatch, tmp_path, declaration):
    header = tmp_path / "example.hpp"
    header.write_text(declaration + "\n", encoding="utf-8")
    parser = CppHeaderParser()
    monkeypatch.setattr(parser, "parse_class_decl", Mock(side_effect=KeyboardInterrupt))

    with pytest.raises(KeyboardInterrupt):
        parser.parse(str(header), wmode=False)


def test_header_parser_keeps_diagnostics_for_parse_errors(monkeypatch, tmp_path, capsys):
    header = tmp_path / "example.hpp"
    header.write_text("struct Example { int value; };\n", encoding="utf-8")
    parser = CppHeaderParser()
    monkeypatch.setattr(parser, "parse_class_decl", Mock(side_effect=ValueError("invalid")))

    with pytest.raises(SystemExit) as failure:
        parser.parse(str(header), wmode=False)

    assert failure.value.code == 1
    assert str(header) in capsys.readouterr().out
