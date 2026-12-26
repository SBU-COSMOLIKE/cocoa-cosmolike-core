"""Regression coverage for shear in joint cap and radial-grid comparisons."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from shared_test_units import nonlimber_checks as joint


STUDY = joint.JointRefinement(
    project="synthetic", probe="3x2pt", space="real", sizes_getter="sizes",
    blocks=("ss", "gs", "gg"), split=("gs", "gg"), projection={},
)
MCMC = {
    "adopt_limber_ss": 0,
    "adopt_limber_gs": 0,
    "adopt_limber_gg": 0,
    "nonlimber_lowrank_gg": 0,
    "integration_accuracy": 0,
    "lmax_nonlimber": 225,
    "nonlimber_tolerance_ss": 0.0002,
    "nonlimber_tolerance_gs": 0.0002,
    "nonlimber_tolerance_gg": 0.001,
    "nonlimber_accuracyboost": 1.0,
}


def masks_for(study):
    size = len(study.blocks)
    return joint.block_masks(
        ci=SimpleNamespace(sizes=lambda: (1,) * size), study=study, n_data=size,
    )


@pytest.mark.parametrize("space", ["real", "fourier"])
def test_joint_detail_scores_include_fkem_shear(space):
    study = replace(STUDY, space=space)
    split = joint._joint_detail_split(study, MCMC)
    assert split == ("ss", "gs", "gg")
    pairs = joint.detail_pairs(MCMC)
    settings = joint.resolve_settings(MCMC)
    masks = masks_for(study)
    # A strict cap increase changes shear as well as the galaxy terms.
    first, second = pairs[0]
    assert (first, second) == ("b1_c225", "b1_c400")
    difference = np.array([0.1, 0.2, 0.3])
    results = {0: ({first: difference, second: np.zeros(3)}, {})}
    assert joint.check_unsplit_blocks(
        results, [(first, second)], masks, split, settings=settings, space=space,
    ) == ["ss", "gs", "gg"]
    precision = np.eye(3)
    precision[0, 1] = precision[1, 0] = 0.5
    score = joint.split_score(
        difference, precision, {block: masks[block] for block in split},
    )
    assert score["ss"] == pytest.approx(0.01)
    assert score["cross"] == pytest.approx(0.02)
    assert score["full"] == pytest.approx(sum(score[block] for block in (*split, "cross")))


def test_detail_split_preserves_driver_policy_for_other_probes():
    with pytest.raises(ValueError, match="adopt_limber_ss"):
        joint._joint_detail_split(STUDY, dict(MCMC, adopt_limber_ss=2))
    selected = replace(STUDY, split_loader=joint.selected_split)
    limber_gs = dict(MCMC, adopt_limber_gs=1)
    assert joint._joint_detail_split(STUDY, limber_gs) == ("ss", "gs", "gg")
    assert joint._joint_detail_split(selected, limber_gs) == ("ss", "gg")
    assert joint._joint_detail_split(selected, dict(limber_gs, adopt_limber_ss=1)) == ("gg",)
    assert joint._joint_detail_split(replace(selected, blocks=("gs", "gg")), MCMC) == (
        "gs", "gg",
    )


@pytest.mark.parametrize(("space", "changes", "allows_shear"), [
    ("real", {"ss_tol": 0.0}, True),
    ("fourier", {"ss_tol": 0.0}, False),
    ("fourier", {"boost": 2.0}, True),
    ("real", {"cap": 400, "gg_cap": 400}, False),
    ("real", {"gs_cap": 400}, True),
    ("real", {"gg_tol": 0.0, "gs_tol": 0.0}, False),
])
def test_only_effective_shear_controls_allow_shear_to_change(space, changes, allows_shear):
    study = replace(STUDY, space=space)
    split = joint._joint_detail_split(study, MCMC)
    first = joint.resolve_settings(MCMC)["b1_c225"] | {"gs_cap": 225, "gg_cap": 225}
    settings = {"a": first, "b": first | changes}
    a = np.ones(3)
    b = a.copy()
    b[0] = np.nextafter(a[0], np.inf)
    args = ({0: ({"a": a, "b": b}, {})}, [("a", "b")], masks_for(study), split)
    if allows_shear:
        assert joint.check_unsplit_blocks(*args, settings=settings, space=space) == ["ss"]
    else:
        with pytest.raises(AssertionError, match="ss block.*identical shear controls"):
            joint.check_unsplit_blocks(*args, settings=settings, space=space)


@pytest.mark.parametrize(("adopt_limber_ss", "changed_block"), [(1, "ss"), (0, "kk")])
def test_joint_detail_guards_limber_shear_and_cmb(adopt_limber_ss, changed_block):
    study = replace(STUDY, blocks=("ss", "gs", "gg", "gk", "ks", "kk"))
    mcmc = dict(MCMC, adopt_limber_ss=adopt_limber_ss)
    split = joint._joint_detail_split(study, mcmc)
    settings = joint.resolve_settings(mcmc)
    first, second = joint.detail_pairs(mcmc)[0]
    masks = masks_for(study)
    a = np.ones(len(study.blocks))
    b = a.copy()
    b[masks[changed_block]] = 2.0
    results = {0: ({first: a, second: b}, {})}
    with pytest.raises(AssertionError, match=f"changes the {changed_block} block"):
        joint.check_unsplit_blocks(results, [(first, second)], masks, split, settings=settings)
