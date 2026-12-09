from unittest.mock import Mock

import pytest

import video


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_synthetic_capture_does_not_swallow_interrupts(monkeypatch, interrupt):
    fallback = Mock()
    monkeypatch.setitem(video.classes, "cancelled", Mock(side_effect=interrupt))
    monkeypatch.setitem(video.classes, "fallback", fallback)

    with pytest.raises(interrupt):
        video.create_capture("synth:class=cancelled", "synth:class=fallback")

    fallback.assert_not_called()


def test_synthetic_capture_preserves_regular_fallback(monkeypatch):
    capture = Mock()
    capture.isOpened.return_value = True
    monkeypatch.setitem(video.classes, "failed", Mock(side_effect=ValueError("invalid size")))
    monkeypatch.setitem(video.classes, "fallback", Mock(return_value=capture))

    assert video.create_capture("synth:class=failed", "synth:class=fallback") is capture
