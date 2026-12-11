"""Check when the reference store reuses an entry and when it computes again.

The tests use toy vectors in a temporary folder (no CAMB, no compiled
interface), so they run in a second:
  - test_hit_after_save: an entry written by save() is reused with the
    same key, and the step's list of used entries says so;
  - test_miss_on_each_key_part: another name, setting, point list or
    physics is a miss, never a reuse;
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
    written as $ROOTDIR, so two checkouts get the same key;
  - test_same_sources_reuse_without_evaluation: an entry computed with
    today's sources is reused and its row evaluator is never called;
  - test_other_sources_check_one_row: other sources give the same key
    and exactly one row evaluation (the row with the largest signal);
    the pass is recorded, and the next lookup reuses the entry with no
    evaluation;
  - test_failing_row_recomputes: a row that differs by CHECK_LIMIT or
    more is a miss; the entry saved again is preferred afterwards;
  - test_pending_entry_without_check_misses: a caller with no row
    evaluator (check=False) never reuses an entry of other sources;
  - test_other_precision_misses: a pending entry scored with another
    precision (changed survey data) is a miss, not an error;
  - test_old_manifest_entry: an entry written while the sources digest
    was part of the key digest is found by its four key parts;
  - test_run_folder_writes_only_its_copy: in a test run the check record
    goes into the run's store, never the committed one, and
    publish_store copies it;
  - test_check_row_index_ties: the check row is the largest signal, the
    lowest index on a tie;
  - test_pass_belongs_to_its_numbers: a pass under sources S1, then a
    failed check and a new save under S2, then S1 again: the new numbers
    are checked again (the old pass does not cover them); a record with
    no payload digest is no pass;
  - test_damaged_checks_file_rechecks: an unreadable checks.json makes
    the entry pending again, never a traceback.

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


class _RowEvaluator:
    """A stand-in row evaluator that records every row it is asked for.

    Calling it returns the stored row plus a constant offset; offset 0
    reproduces the stored row exactly.
    """

    def __init__(
        self,
        vectors,  # float64 array (n_points, n_data), the stored rows
        offset=0.0,  # value added to every retained entry of the row
    ):
        self.vectors = vectors
        self.offset = offset
        self.rows = []

    def __call__(
        self,
        row,  # row index asked for
    ):
        self.rows.append(row)
        fresh = self.vectors[row].copy()
        # masked entries stay zero, as in a CosmoLike masked vector
        fresh[fresh != 0.0] += self.offset
        return fresh


def _old_key(
    key,  # reference_key() result
):
    """Return a copy of a key filed under the digest that held the sources."""
    old = dict(key)
    old["key_sha256"] = store.canonical_digest(value={
        "name": key["name"],
        "setting_sha256": key["setting_sha256"],
        "points_sha256": key["points_sha256"],
        "identity_sha256": key["identity_sha256"],
    })
    return old


def test_same_sources_reuse_without_evaluation(tmp_path):
    """An entry of today's sources is reused; no row is computed."""
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)
    later = _context(tmp_path)
    again = _key(later, setting, points)
    entry = store.lookup(context=later, key=again, check=True)
    assert entry is not None and not entry["check_pending"]
    evaluator = _RowEvaluator(vectors=vectors)
    assert store.check_stored_row(context=later, key=again, entry=entry,
                                  precision=precision, evaluate_row=evaluator)
    assert [] == evaluator.rows
    assert not (tmp_path / "Cocoa" / "store" / store.CHECKS_NAME).exists()


def test_other_sources_check_one_row(tmp_path):
    """Other sources: the same key, one row computed, the pass recorded."""
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)

    changed = _context(tmp_path, sources=OTHER_SOURCES)
    again = _key(changed, setting, points)
    assert again["key_sha256"] == key["key_sha256"]
    assert again["identity_sha256"] != key["identity_sha256"]
    entry = store.lookup(context=changed, key=again, check=True)
    assert entry["check_pending"]
    assert "one row is checked" in again["reason"]
    # nothing is listed as reused before the check passes
    assert [] == changed["used"]
    evaluator = _RowEvaluator(vectors=vectors, offset=1.e-9)
    assert store.check_stored_row(context=changed, key=again, entry=entry,
                                  precision=precision, evaluate_row=evaluator)
    # row 2 has the largest signal v^T C^-1 v of the toy rows
    assert [2] == evaluator.rows
    assert "reused" == changed["used"][-1]["status"]
    checks = store.read_checks(path=tmp_path / "Cocoa" / "store")
    record = checks[key["key_sha256"]]
    assert OTHER_SOURCES == record["computation_sources_sha256"]
    assert entry["payload_sha256"] == record["payload_sha256"]
    assert 2 == record["row"] and record["delta_chi2"] < store.CHECK_LIMIT

    # the next lookup with the same sources needs no evaluation
    next_run = _context(tmp_path, sources=OTHER_SOURCES)
    third = _key(next_run, setting, points)
    entry = store.lookup(context=next_run, key=third, check=True)
    assert not entry["check_pending"]
    assert "passed its check" in third["reason"]
    evaluator = _RowEvaluator(vectors=vectors)
    assert store.check_stored_row(context=next_run, key=third, entry=entry,
                                  precision=precision, evaluate_row=evaluator)
    assert [] == evaluator.rows


def test_failing_row_recomputes(tmp_path):
    """A row that differs is a miss; the entry saved again wins afterwards."""
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    store.save(context=context, key=_old_key(key), vectors=vectors,
               precision=precision, mask=mask)

    changed = _context(tmp_path, sources=OTHER_SOURCES)
    again = _key(changed, setting, points)
    entry = store.lookup(context=changed, key=again, check=True)
    evaluator = _RowEvaluator(vectors=vectors, offset=0.01)
    assert not store.check_stored_row(context=changed, key=again, entry=entry,
                                      precision=precision, evaluate_row=evaluator)
    assert 1 == len(evaluator.rows)
    assert "computed again" in again["reason"]
    assert not (tmp_path / "Cocoa" / "store" / store.CHECKS_NAME).exists()
    # the caller's miss path: the whole reference computed and saved
    store.save(context=changed, key=again, vectors=2 * vectors,
               precision=precision, mask=mask)
    assert "recomputed" == changed["used"][-1]["status"]
    # both entries match the key parts; the one of today's sources wins
    entry = store.lookup(context=_context(tmp_path, sources=OTHER_SOURCES),
                         key=_key(changed, setting, points), check=True)
    assert not entry["check_pending"]
    np.testing.assert_array_equal(entry["vectors"], 2 * vectors)
    # with a third sources digest neither entry is current; the entry
    # filed under the new key digest (the newest write) is checked
    third = _context(tmp_path, sources="4" * 64)
    entry = store.lookup(context=third, key=_key(third, setting, points), check=True)
    assert entry["check_pending"]
    assert key["key_sha256"] == entry["manifest_key"]


def test_pending_entry_without_check_misses(tmp_path):
    """A step with no row evaluator computes an entry of other sources again."""
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)
    changed = _context(tmp_path, sources=OTHER_SOURCES)
    again = _key(changed, setting, points)
    assert store.lookup(context=changed, key=again) is None
    assert "runs no row check" in again["reason"]


def test_other_precision_misses(tmp_path):
    """A pending entry scored with another precision is computed again."""
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)
    changed = _context(tmp_path, sources=OTHER_SOURCES)
    again = _key(changed, setting, points)
    entry = store.lookup(context=changed, key=again, check=True)
    other_precision = precision.copy()
    other_precision[0, 0] = 1.5
    evaluator = _RowEvaluator(vectors=vectors)
    assert not store.check_stored_row(context=changed, key=again, entry=entry,
                                      precision=other_precision, evaluate_row=evaluator)
    assert [] == evaluator.rows
    assert "another precision" in again["reason"]


def test_old_manifest_entry(tmp_path):
    """An entry filed under the digest that held the sources is still found."""
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    old = _old_key(key)
    assert old["key_sha256"] != key["key_sha256"]
    store.save(context=context, key=old, vectors=vectors, precision=precision, mask=mask)
    # the same sources: reused at once
    entry = store.lookup(context=_context(tmp_path), key=_key(context, setting, points))
    assert entry is not None and not entry["check_pending"]
    assert old["key_sha256"] == entry["manifest_key"]
    # other sources: the row check decides
    changed = _context(tmp_path, sources=OTHER_SOURCES)
    again = _key(changed, setting, points)
    entry = store.lookup(context=changed, key=again, check=True)
    assert entry["check_pending"]
    assert store.check_stored_row(context=changed, key=again, entry=entry,
                                  precision=precision,
                                  evaluate_row=_RowEvaluator(vectors=vectors))
    checked, problems = store.verify_store(path=tmp_path / "Cocoa" / "store")
    assert 1 == checked and [] == problems


def test_run_folder_writes_only_its_copy(tmp_path):
    """In a test run the check record goes into the run's store only."""
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)
    committed = tmp_path / "Cocoa" / "store"
    before = {}
    for path in sorted(committed.iterdir()):
        before[path.name] = path.read_bytes()

    run_store = tmp_path / "run" / "store"
    run = store.make_context(
        path=run_store,
        cocoa_root=tmp_path / "Cocoa",
        sources_sha256=OTHER_SOURCES,
        producer="projects/toy/tests/data_vector/toy.py",
        committed=committed,
    )
    again = _key(run, setting, points)
    entry = store.lookup(context=run, key=again, check=True)
    assert entry["check_pending"] and committed == entry["store"]
    assert store.check_stored_row(context=run, key=again, entry=entry,
                                  precision=precision,
                                  evaluate_row=_RowEvaluator(vectors=vectors))
    after = {}
    for path in sorted(committed.iterdir()):
        after[path.name] = path.read_bytes()
    assert before == after
    assert key["key_sha256"] in store.read_checks(path=run_store)
    # the run's next lookup reads its own record
    second = _key(run, setting, points)
    assert not store.lookup(context=run, key=second, check=True)["check_pending"]
    # write=False (an MPI rank other than 0) decides without a record
    quiet_store = tmp_path / "quiet" / "store"
    quiet = store.make_context(
        path=quiet_store,
        cocoa_root=tmp_path / "Cocoa",
        sources_sha256=OTHER_SOURCES,
        producer="projects/toy/tests/data_vector/toy.py",
        committed=committed,
    )
    third = _key(quiet, setting, points)
    entry = store.lookup(context=quiet, key=third, check=True)
    assert store.check_stored_row(context=quiet, key=third, entry=entry,
                                  precision=precision,
                                  evaluate_row=_RowEvaluator(vectors=vectors),
                                  write=False)
    assert not quiet_store.exists()
    # publishing copies the record into the committed store
    written = store.publish_store(run_store=run_store, committed=committed)
    assert [str(committed / store.CHECKS_NAME)] == written
    assert key["key_sha256"] in store.read_checks(path=committed)


def test_check_row_index_ties():
    """The check row has the largest signal; a tie takes the lowest index."""
    precision = np.diag([1.0, 2.0, 0.0])
    vectors = np.array([
        [1.0, 0.0, 5.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.5, 9.0],
        [0.0, 1.0, 0.0],
    ])
    # signals: 1, 2, 1.5, 2 (the masked third entry does not count)
    assert 1 == store.check_row_index(vectors=vectors, precision=precision)


def test_pass_belongs_to_its_numbers(tmp_path):
    """A pass covers the numbers it checked, not a later save under the key."""
    setting, points, vectors, precision, mask = _toy(tmp_path)
    first_sources = "5" * 64
    second_sources = "6" * 64
    context = _context(tmp_path)
    store.save(context=context, key=_key(context, setting, points), vectors=vectors,
               precision=precision, mask=mask)
    # sources S1: the row agrees, the pass is recorded
    first = _context(tmp_path, sources=first_sources)
    key = _key(first, setting, points)
    entry = store.lookup(context=first, key=key, check=True)
    assert store.check_stored_row(context=first, key=key, entry=entry,
                                  precision=precision,
                                  evaluate_row=_RowEvaluator(vectors=vectors))
    # sources S2: the row differs; the miss path saves other numbers
    # under the same key
    second = _context(tmp_path, sources=second_sources)
    key = _key(second, setting, points)
    entry = store.lookup(context=second, key=key, check=True)
    assert not store.check_stored_row(context=second, key=key, entry=entry,
                                      precision=precision,
                                      evaluate_row=_RowEvaluator(vectors=vectors,
                                                                 offset=0.01))
    store.save(context=second, key=key, vectors=2 * vectors, precision=precision,
               mask=mask)
    # sources S1 again: the S1 pass checked the old numbers only
    again = _context(tmp_path, sources=first_sources)
    key = _key(again, setting, points)
    entry = store.lookup(context=again, key=key, check=True)
    np.testing.assert_array_equal(entry["vectors"], 2 * vectors)
    assert entry["check_pending"]
    assert store.lookup(context=again, key=_key(again, setting, points)) is None
    evaluator = _RowEvaluator(vectors=2 * vectors)
    assert store.check_stored_row(context=again, key=key, entry=entry,
                                  precision=precision, evaluate_row=evaluator)
    assert 1 == len(evaluator.rows)
    # a record without the payload digest is no pass
    folder = tmp_path / "Cocoa" / "store"
    checks = store.read_checks(path=folder)
    del checks[key["key_sha256"]]["payload_sha256"]
    (folder / store.CHECKS_NAME).write_text(json.dumps(checks))
    later = _context(tmp_path, sources=first_sources)
    assert store.lookup(context=later, key=_key(later, setting, points),
                        check=True)["check_pending"]


def test_damaged_checks_file_rechecks(tmp_path):
    """An unreadable checks.json repeats the row check instead of stopping."""
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    store.save(context=context, key=_key(context, setting, points), vectors=vectors,
               precision=precision, mask=mask)
    changed = _context(tmp_path, sources=OTHER_SOURCES)
    key = _key(changed, setting, points)
    entry = store.lookup(context=changed, key=key, check=True)
    assert store.check_stored_row(context=changed, key=key, entry=entry,
                                  precision=precision,
                                  evaluate_row=_RowEvaluator(vectors=vectors))
    checks_path = tmp_path / "Cocoa" / "store" / store.CHECKS_NAME
    whole = checks_path.read_text()
    checks_path.write_text(whole[: len(whole) // 2])
    later = _context(tmp_path, sources=OTHER_SOURCES)
    entry = store.lookup(context=later, key=_key(later, setting, points), check=True)
    assert entry["check_pending"]
    checks_path.write_text("[1, 2]")
    assert {} == store.read_checks(path=tmp_path / "Cocoa" / "store")


def test_reuse_rows_of_replaced_sample(tmp_path):
    """The kept rows of an old sample come back; a pending entry needs its row check."""
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    store.save(context=context, key=_key(context, setting, points), vectors=vectors,
               precision=precision, mask=mask)
    # row 1 replaced: rows 0 and 2 are reused, in the new order
    new_points = [points[2], {"omegam": 0.33, "As_1e9": 1.9}, points[0]]
    later = _context(tmp_path)
    reused = store.reuse_rows(context=later, old_key=_key(later, setting, points),
                              old_points=points, new_points=new_points)
    assert sorted(reused["rows"]) == [0, 2]
    np.testing.assert_array_equal(reused["rows"][0], vectors[2])
    np.testing.assert_array_equal(reused["rows"][2], vectors[0])
    # computed with other sources: a miss without a row check, reused after one
    other = _context(tmp_path, sources=OTHER_SOURCES)
    assert store.reuse_rows(context=other, old_key=_key(other, setting, points),
                            old_points=points, new_points=new_points) is None
    checked = store.reuse_rows(context=other, old_key=_key(other, setting, points),
                               old_points=points, new_points=new_points,
                               precision=precision, evaluate_row=lambda row: vectors[row])
    assert sorted(checked["rows"]) == [0, 2]
