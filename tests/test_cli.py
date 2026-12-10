"""The command line, run against the configs shipped in the repository."""

from pathlib import Path

from pitstop.cli import main

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def run(capsys, *argv):
    code = main(["--configs", str(CONFIGS), *argv])
    out, err = capsys.readouterr()
    return code, out, err


def test_models_lists_every_recipe(capsys):
    code, out, _ = run(capsys, "models")
    assert code == 0
    for path in (CONFIGS / "models").glob("*.yaml"):
        assert path.stem in out


def test_check_shows_the_train_command(capsys):
    code, out, _ = run(capsys, "check", "503-f0-plain-s1")
    assert code == 0
    assert "nnUNetv2_train 503 3d_fullres 0 -tr nnUNetTrainer -p nnUNetPlans" in out


def test_missing_experiment_is_one_line_not_a_traceback(capsys):
    code, _, err = run(capsys, "check", "no-such-experiment")
    assert code == 1
    assert err.startswith("pitstop: ") and "no-such-experiment" in err
