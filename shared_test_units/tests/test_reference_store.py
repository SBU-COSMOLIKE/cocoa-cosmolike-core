"""Check when the reference store reuses an entry and when it computes again.

The tests use toy vectors in a temporary folder (no CAMB, no compiled
interface), so they run in a second:
  - test_hit_after_save: an entry written by save() is reused with the
    same key, and the step's list of used entries says so;
  - test_miss_on_each_key_part: another name, setting, point list or
    computation identity is a miss, never a reuse;
  - test_recompute_option_misses: --recompute-references turns a stored
    entry into a miss;
  - test_lfs_pointer_misses: a file that is only a Git LFS pointer (a
    clone without "git lfs pull") is a miss, and verify_store reports it;
  - test_changed_numbers_miss: a file whose numbers differ from the
    manifest digest, or a truncated file, is a miss, and verify_store
    reports it;
  - test_atomic_write_keeps_other_entries: save() leaves no temporary
    file, replaces the entry of the same key and keeps the others;
  - test_check_entry_refuses_other_data: a reused entry is refused when
    the precision, the mask or the number of points of the run differ;
  - test_paths_do_not_enter_the_key: the Cocoa folder inside a setting is
    written as $ROOTDIR, so two checkouts get the same key.

Run this file with pytest from the activated Cocoa environment.
"""

import json

import numpy as np
import pytest

from shared_test_units import reference_store as store


# A digest that stands for the computation sources of a checkout; the
# tests never hash CosmoLike or CAMB.
SOURCES = "0" * 64
# A second digest: the same tests with changed computation sources.
OTHER_SOURCES = "1" * 64


def _context(
    tmp_path,  # pytest's temporary folder
    sources=SOURCES,  # stand-in computation sources digest
    recompute=False,  # --recompute-references
):
    """Return a store context in tmp_path/store with a fake Cocoa folder."""
    return store.make_context(
        path=tmp_path / "Cocoa" / "store",
        cocoa_root=tmp_path / "Cocoa",
        sources_sha256=sources,
        producer="projects/toy/tests/data_vector/toy.py",
        recompute=recompute,
    )


def _toy(
    tmp_path,  # pytest's temporary folder
):
    """Return a setting, three points, vectors, a precision and its mask.

    The precision is diagonal with one masked data point (index 2), as
    CosmoLike's masked inverse covariance has zero rows there.
    """
    setting = {
        "likelihood": {
            "integration_accuracy": 7,
            "path": str(tmp_path / "Cocoa" / "external_modules" / "data" / "toy"),
        },
        "camb": {"AccuracyBoost": 3},
    }
    points = [
        {"omegam": 0.30, "As_1e9": 2.1},
        {"omegam": 0.31, "As_1e9": 2.0},
        {"omegam": 0.29, "As_1e9": 2.2},
    ]
    precision = np.diag([1.0, 2.0, 0.0, 4.0])
    vectors = np.arange(12, dtype="float64").reshape(3, 4) / 7.0
    vectors[:, 2] = 0.0
    mask = store.mask_from_precision(precision=precision)
    return setting, points, vectors, precision, mask


def _key(
    context,  # store context
    setting,  # setting dict
    points,  # list of points
    name="toy/lsst.combo/reference",  # entry name
    physics="2" * 64,  # stand-in physics digest
):
    """Return the key of the toy reference."""
    return store.reference_key(
        context=context,
        name=name,
        setting=setting,
        points=points,
        physics_sha256=physics,
    )


def test_hit_after_save(tmp_path):
    """A saved entry comes back with the same numbers and is listed as reused."""
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    assert store.lookup(context=context, key=key) is None
    assert "no stored entry" in key["reason"]
    store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)
    assert "recomputed" == context["used"][-1]["status"]

    later = _context(tmp_path)
    again = _key(later, setting, points)
    entry = store.lookup(context=later, key=again)
    assert entry is not None
    np.testing.assert_array_equal(entry["vectors"], vectors)
    np.testing.assert_array_equal(entry["mask"], mask)
    store.check_entry(entry=entry, precision=precision, mask=mask, count=3)
    assert "reused" == later["used"][-1]["status"]
    assert later["used"][-1]["file"].startswith("store/")
    # the manifest is plain JSON text with the full setting
    manifest = json.loads((tmp_path / "Cocoa" / "store" / store.MANIFEST_NAME).read_text())
    listed = manifest["entries"][key["key_sha256"]]
    assert listed["setting"]["camb"]["AccuracyBoost"] == 3
    assert listed["producer"] == "projects/toy/tests/data_vector/toy.py"
    assert 1 == len(store.usage_lines(context=later))


def test_miss_on_each_key_part(tmp_path):
    """Another name, setting, point list or identity never reuses the entry."""
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)

    other_setting = json.loads(json.dumps(setting))
    other_setting["likelihood"]["integration_accuracy"] = 8
    other_points = json.loads(json.dumps(points))
    other_points[1]["omegam"] = 0.3100000001
    keys = [
        _key(context, setting, points, name="toy/lsst.combo/finer"),
        _key(context, other_setting, points),
        _key(context, setting, other_points),
        _key(context, setting, points[::-1]),
        _key(context, setting, points, physics="3" * 64),
        _key(_context(tmp_path, sources=OTHER_SOURCES), setting, points),
    ]
    for changed in keys:
        assert changed["key_sha256"] != key["key_sha256"]
        assert store.lookup(context=context, key=changed) is None
        assert "no stored entry" in changed["reason"]


def test_recompute_option_misses(tmp_path):
    """--recompute-references computes a stored reference again."""
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)
    forced = _context(tmp_path, recompute=True)
    again = _key(forced, setting, points)
    assert store.lookup(context=forced, key=again) is None
    assert "--recompute-references" == again["reason"]


def test_lfs_pointer_misses(tmp_path):
    """A Git LFS pointer in place of the file is a miss and a reported problem."""
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    name = store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)
    pointer = (
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:" + "a" * 64 + "\nsize 1234\n"
    )
    (tmp_path / "Cocoa" / "store" / name).write_text(pointer)
    again = _key(context, setting, points)
    assert store.lookup(context=context, key=again) is None
    assert "Git LFS pointer" in again["reason"]
    checked, problems = store.verify_store(path=tmp_path / "Cocoa" / "store")
    assert 0 == checked
    assert 1 == len(problems) and "Git LFS pointer" in problems[0]


def test_changed_numbers_miss(tmp_path):
    """A file whose numbers differ from the manifest digest is computed again."""
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    name = store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)
    changed = vectors.copy()
    changed[0, 0] += 1.e-12
    store.save_npz_deterministic(
        path=tmp_path / "Cocoa" / "store" / name,
        arrays={
            "vectors": changed,
            "mask": mask,
            "precision_sha256": np.array(store.precision_digest(precision=precision)),
            "key_sha256": np.array(key["key_sha256"]),
        },
    )
    again = _key(context, setting, points)
    assert store.lookup(context=context, key=again) is None
    assert "differ from the manifest digest" in again["reason"]
    checked, problems = store.verify_store(path=tmp_path / "Cocoa" / "store")
    assert 0 == checked and 1 == len(problems)
    # a truncated file is a miss for lookup and a listed problem for
    # verify_store, never a traceback
    whole = (tmp_path / "Cocoa" / "store" / name).read_bytes()
    (tmp_path / "Cocoa" / "store" / name).write_bytes(whole[: len(whole) // 2])
    again = _key(context, setting, points)
    assert store.lookup(context=context, key=again) is None
    assert "cannot be read" in again["reason"]
    checked, problems = store.verify_store(path=tmp_path / "Cocoa" / "store")
    assert 0 == checked and 1 == len(problems) and "cannot be read" in problems[0]


def test_atomic_write_keeps_other_entries(tmp_path):
    """save() leaves no temporary file, replaces its own entry, keeps the others."""
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    first = _key(context, setting, points)
    second = _key(context, setting, points, name="toy/lsst.combo/finer")
    store.save(context=context, key=first, vectors=vectors, precision=precision, mask=mask)
    store.save(context=context, key=second, vectors=2 * vectors, precision=precision, mask=mask)
    # the same key written again replaces its file and its manifest line
    store.save(context=context, key=first, vectors=3 * vectors, precision=precision, mask=mask)
    folder = tmp_path / "Cocoa" / "store"
    leftovers = sorted(path.name for path in folder.iterdir() if path.name.endswith(".tmp"))
    assert [] == leftovers
    manifest = store.read_manifest(path=folder)
    assert {first["key_sha256"], second["key_sha256"]} == set(manifest["entries"])
    assert 2 == len(list(folder.glob("*.npz")))
    entry = store.lookup(context=_context(tmp_path), key=_key(context, setting, points))
    np.testing.assert_array_equal(entry["vectors"], 3 * vectors)
    checked, problems = store.verify_store(path=folder)
    assert 2 == checked and [] == problems


def test_check_entry_refuses_other_data(tmp_path):
    """A reused entry needs the run's precision, mask and number of points."""
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)
    entry = store.lookup(context=context, key=_key(context, setting, points))
    other_precision = precision.copy()
    other_precision[0, 0] = 1.5
    with pytest.raises(ValueError, match="precision digest"):
        store.check_entry(entry=entry, precision=other_precision, mask=mask, count=3)
    other_mask = mask.copy()
    other_mask[0] = 0
    with pytest.raises(ValueError, match="mask"):
        store.check_entry(entry=entry, precision=precision, mask=other_mask, count=3)
    with pytest.raises(ValueError, match="shape"):
        store.check_entry(entry=entry, precision=precision, mask=mask, count=2)


def test_paths_do_not_enter_the_key(tmp_path):
    """The same setting in two checkouts gives the same key."""
    setting, points, _, _, _ = _toy(tmp_path)
    here = _context(tmp_path)
    there = store.make_context(
        path=tmp_path / "elsewhere" / "store",
        cocoa_root=tmp_path / "elsewhere" / "Cocoa",
        sources_sha256=SOURCES,
        producer="projects/toy/tests/data_vector/toy.py",
    )
    moved = json.loads(json.dumps(setting))
    moved["likelihood"]["path"] = str(
        tmp_path / "elsewhere" / "Cocoa" / "external_modules" / "data" / "toy")
    first = _key(here, setting, points)
    second = _key(there, moved, points)
    assert first["setting"]["likelihood"]["path"].startswith(store.COCOA_PLACEHOLDER)
    assert first["key_sha256"] == second["key_sha256"]
