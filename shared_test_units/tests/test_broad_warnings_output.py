"""Projection terminal output for broad warnings and focused failures."""

from shared_test_units.terminal_output import show_step


def test_broad_warning_keeps_rows_distances_and_table(capsys):
    lines = [
        "      Block isolation    1 blocks × 50 points",
        "  integration_accuracy_ss   finest distinct grids   largest Δχ² 0.003 "
        "over 50 points (1 alternate pairs)",
        "  WARNING  integration_accuracy_ss   same_shear_grid at rows [25, 38] "
        "(delta chi2 = [0.0, 0.5])",
        "  integration_accuracy_ss   max Δχ²   ×4 vs ×8 0.001   ×16 vs ×32 0.002",
    ]
    show_step(stage=2, name="projections_shear", ranks=1, lines=lines)
    output = capsys.readouterr().out
    assert output.count("Required Δχ² < 0.2") == 1
    assert "WARNING  integration_accuracy_ss" in output
    assert "same_shear_grid" in output and "[25, 38]" in output
    assert "delta chi2 = [0.0, 0.5]" in output
    assert "×4 vs ×8 0.001" in output
    assert "finest distinct grids" in output
    assert "FAIL" not in output
    assert "Projection settings remain uncertified" not in output


def test_mixed_warnings_and_focused_failure(capsys):
    lines = [
        "  WARNING  integration_accuracy_ss   x4_to_x8_unstable at rows [25] "
        "(delta chi2 = [0.3])",
        "  FAIL  pk_z_refinement   x2_fails_focused at rows [3]",
        "  WARNING  integration_accuracy_ss   unresolved_cutoff at rows [38] "
        "(delta chi2 = [0.0])",
        "ValueError: shear cannot certify the listed projection settings",
    ]
    show_step(stage=2, name="projections_shear", ranks=6, lines=lines)
    output = capsys.readouterr().out
    assert output.count("Required Δχ² < 0.2") == 1
    assert output.count("WARNING  integration_accuracy_ss") == 2
    assert "×4 and ×8 references disagree" in output
    assert "unresolved_cutoff" in output and "[38]" in output
    assert "FAIL  pk_z_refinement" in output
    assert "×2 fails the focused check" in output and "[3]" in output
    assert output.count("Projection settings remain uncertified") == 1


def test_ansi_wrapped_producer_lines_are_parsed(capsys):
    lines = [
        "\x1b[1;33m  WARNING  integration_accuracy_ss   same_shear_grid "
        "at rows [25, 38] (delta chi2 = [0.0, 0.5])\x1b[0m",
        "\x1b[1;31m  FAIL  integration_accuracy_gg   x4_to_x8_unstable "
        "at rows [4]\x1b[0m",
        "ValueError: shear cannot certify the listed projection settings",
    ]
    show_step(stage=2, name="projections_3x2pt", ranks=6, lines=lines)
    output = capsys.readouterr().out
    assert "\x1b[" not in output
    assert "WARNING  integration_accuracy_ss" in output
    assert "delta chi2 = [0.0, 0.5]" in output
    assert "FAIL  integration_accuracy_gg" in output
    assert "×4 and ×8 references disagree" in output
