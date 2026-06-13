"""Tests for the hello_world module."""

from my_mini_swe.run.hello_world import hello


def test_hello_world_default(capsys):
    """hello() with no arguments prints Hello, World!."""
    hello(name="World")
    captured = capsys.readouterr()
    assert captured.out.strip() == "Hello, World!"


def test_hello_world_custom_name(capsys):
    """hello() with a custom name."""
    hello(name="GitHub")
    captured = capsys.readouterr()
    assert captured.out.strip() == "Hello, GitHub!"


def test_hello_world_empty_name(capsys):
    """hello() with an empty name."""
    hello(name="")
    captured = capsys.readouterr()
    assert captured.out.strip() == "Hello, !"
