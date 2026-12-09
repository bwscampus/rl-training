import pytest

from g1t.cli import COMMANDS, main


def test_help_lists_every_command(capsys):
    assert main([]) == 0
    text = capsys.readouterr().out
    assert all(line in text for c in COMMANDS.values() for line in c.usage)


def test_an_unknown_command_is_refused(capsys):
    with pytest.raises(SystemExit):
        main(["fly"])
    assert "unknown command" in capsys.readouterr().err


def test_g1_lab_is_importable():
    from g1.core import limits
    assert limits.ROOT.exists()
