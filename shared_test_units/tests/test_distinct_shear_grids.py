"""Small synthetic checks of adaptive shear-grid selection and broad warnings."""

from copy import deepcopy

import numpy as np
import pytest

from shared_test_units.survey_points_and_blocks import (
    COUNT,
    choose_grids,
    grid_scores,
    projection_responses,
    _extra_shear_factors,
)


CONTROL = "integration_accuracy_ss"
LEVELS = (2, 4, 8, 16, 32)


def bank(nodes=True):
    values = {"ordinary": 1.0, **{f"x{x}": float(x) for x in LEVELS}}
    base = {"values": values}
    for level in LEVELS[1:]:
        base[f"ordinary_to_x{level}"] = 0.01
        base[f"x2_to_x{level}"] = 0.01
    for left, right in zip(LEVELS[1:], LEVELS[2:]):
        base[f"x{left}_to_x{right}"] = 0.01
    if nodes:
        base["nodes"] = {"ordinary": 96, "x2": 192, "x4": 32768,
                         "x8": 32768, "x16": 32768, "x32": 32768,
                         "x64": 49152}
        base["extra_levels"] = {"x64": {"value": 64.0, "ordinary_to": 0.01,
                                        "x2_to": 0.01, "prev_to": 0.01}}
    return [{CONTROL: deepcopy(base)} for _ in range(2 * COUNT)]


def test_distinct_extra_pair_on_each_row():
    result = choose_grids(bank())
    assert result["reference_pairs"][CONTROL] == ["x16", "x32"]
    assert result["selected"][CONTROL] == 1.0
    assert len(result["shear_reference_pairs"]) == 2 * COUNT
    assert result["shear_reference_pairs"][25] == {
        "pair": ["x32", "x64"], "nodes": [32768, 49152], "distance": 0.01,
    }
    assert result["unresolved"] == result["broad_unresolved"] == {}


def test_bank_wide_fallback_advances_when_a_base_pair_collapses():
    rows = bank()
    for row in rows:
        row[CONTROL]["nodes"].update(x16=40960, x32=49152, x64=57344)
    result = choose_grids(rows)
    assert result["reference_pairs"][CONTROL] == ["x16", "x32"]
    assert result["shear_reference_pairs"][25]["pair"] == ["x16", "x32"]
    assert result["selected"][CONTROL] == 1.0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1])
def test_all_base_and_extra_distances_are_validated(bad):
    rows = bank()
    rows[25][CONTROL]["extra_levels"]["x64"]["prev_to"] = bad
    with pytest.raises(ValueError, match="extra shear prev_to at point 25"):
        choose_grids(rows)
    rows = bank(False)
    rows[25][CONTROL]["x4_to_x8"] = bad
    with pytest.raises(ValueError, match="point 25"):
        choose_grids(rows)


@pytest.mark.parametrize("bad", [True, 0.5, float("inf")])
def test_node_counts_must_be_finite_whole_numbers(bad):
    rows = bank()
    rows[25][CONTROL]["nodes"]["x64"] = bad
    with pytest.raises(ValueError, match="node count .* point 25"):
        choose_grids(rows)


def test_incomplete_nodes_and_bad_extra_factors_fail():
    rows = bank()
    del rows[25][CONTROL]["nodes"]["x64"]
    with pytest.raises(ValueError, match="Incomplete shear nodes at point 25"):
        choose_grids(rows)
    rows = bank()
    del rows[25][CONTROL]["nodes"]
    with pytest.raises(ValueError, match="Incomplete shear nodes across"):
        choose_grids(rows)
    rows = bank()
    rows[25][CONTROL]["extra_levels"] = {"x48": {"value": 48.0,
        "ordinary_to": 0.01, "x2_to": 0.01, "prev_to": 0.01}}
    with pytest.raises(ValueError, match="Invalid extra shear factor"):
        choose_grids(rows)


def test_broad_reference_failures_warn_and_exclude():
    rows = bank()
    rows[25][CONTROL]["nodes"]["x64"] = 0
    rows[26][CONTROL]["nodes"]["x64"] = 32768
    rows[27][CONTROL]["extra_levels"]["x64"]["prev_to"] = 1.0
    rows[28][CONTROL]["extra_levels"]["x64"]["ordinary_to"] = 1.0
    result = choose_grids(rows)
    assert result["selected"][CONTROL] == 1.0
    assert result["unresolved"] == {}
    warning = result["broad_unresolved"][CONTROL]
    assert warning["reason"] == "unresolved_cutoff"
    assert warning["points"] == [25, 26, 27]
    assert [entry["row"] for entry in warning["details"]] == [25, 26, 27]
    assert result["broad_failures"][CONTROL] == [28]


def test_all_broad_rows_can_be_excluded_without_losing_focused_choice():
    rows = bank()
    for index in range(COUNT, 2 * COUNT):
        rows[index][CONTROL]["nodes"]["x64"] = 0
    result = choose_grids(rows)
    assert result["selected"][CONTROL] == 1.0
    assert result["broad_unresolved"][CONTROL]["points"] == list(
        range(COUNT, 2 * COUNT))
    assert CONTROL not in result["broad_failures"]


def test_focused_failure_keeps_priority_over_broad_warning():
    rows = bank()
    rows[3][CONTROL]["nodes"]["x64"] = 0
    rows[25][CONTROL]["extra_levels"]["x64"]["prev_to"] = 1.0
    result = choose_grids(rows)
    assert result["selected"][CONTROL] is None
    assert result["unresolved"][CONTROL] == {
        "reason": "unresolved_cutoff", "points": [3],
    }
    assert result["shear_reference_pairs"][3] is None


def test_focused_collapse_outweighs_broad_cutoff():
    rows = bank()
    rows[3][CONTROL]["nodes"]["x64"] = 32768
    rows[25][CONTROL]["nodes"]["x64"] = 0
    result = choose_grids(rows)
    assert result["selected"][CONTROL] is None
    assert result["unresolved"][CONTROL] == {
        "reason": "same_shear_grid", "points": [3],
    }


def test_focused_unstable_pair_is_hard_failure_and_no_nodes_schema_stays_old():
    rows = bank()
    rows[3][CONTROL]["extra_levels"]["x64"]["prev_to"] = 1.0
    result = choose_grids(rows)
    assert result["selected"][CONTROL] is None
    assert result["unresolved"][CONTROL]["points"] == [3]
    old = choose_grids(bank(False))
    assert "shear_reference_pairs" not in old
    assert old["reference_pairs"][CONTROL] == ["x4", "x8"]


def test_extra_score_order_is_numeric_and_prev_to_is_adjacent():
    vectors = {"ordinary": np.array([0.0])}
    for level in LEVELS:
        vectors[f"grid:{CONTROL}={level}"] = np.array([float(level)])
    vectors[f"extra_grid:{CONTROL}=128"] = np.array([128.0])
    vectors[f"extra_grid:{CONTROL}=64"] = np.array([64.0])
    extra = grid_scores(vectors, np.eye(1))[CONTROL]["extra_levels"]
    assert list(extra) == ["x64", "x128"]
    assert extra["x64"]["prev_to"] == (64 - 32) ** 2
    assert extra["x128"]["prev_to"] == (128 - 64) ** 2
    vectors[f"extra_grid:{CONTROL}=48"] = np.array([48.0])
    with pytest.raises(ValueError, match="Invalid extra shear continuation"):
        grid_scores(vectors, np.eye(1))


def test_extra_grid_is_checked_for_block_leakage_without_response_key():
    vectors = {"ordinary": np.zeros(2)}
    for level in LEVELS:
        vectors[f"grid:{CONTROL}={level}"] = np.array([float(level), 0.0])
    vectors[f"extra_grid:{CONTROL}=64"] = np.array([64.0, 0.0])
    vectors["ss:non-Limber; matched"] = np.zeros(2)
    vectors["ss:Limber; matched"] = np.array([1.0, 0.0])
    layout = {"ss": (0, 1, 1)}
    counts = projection_responses(vectors, layout, np.ones(2, dtype=int))
    assert not any(key.startswith("extra_grid:") for key in counts)
    vectors[f"extra_grid:{CONTROL}=64"][1] = 1.0
    with pytest.raises(AssertionError, match="changed a later block"):
        projection_responses(vectors, layout, np.ones(2, dtype=int))


def test_distinct_shear_requests_skip_redundant_factors_and_respect_the_cap():
    orders = {1: 96, 2: 192, 4: 32768, 8: 32768, 16: 32768, 32: 32768}
    factors = _extra_shear_factors(0, 1.0, LEVELS, orders)
    assert next(factors) == 512
    orders[512] = 49152
    assert list(factors) == []
    orders[512] = 32768
    assert list(_extra_shear_factors(0, 1.0, LEVELS, orders)) == [512]
    orders[4] = 384
    assert list(_extra_shear_factors(0, 1.0, LEVELS, orders)) == []
    orders[4] = 32768
    orders[1] = 0
    assert list(_extra_shear_factors(0, 1.0, LEVELS, orders)) == []
