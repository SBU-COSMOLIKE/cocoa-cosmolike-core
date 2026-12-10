"""Keep refined reference data vectors so that a later run can reuse them.

What a reference is. An accuracy test compares the data vector d of a
candidate setting with the data vector d_ref of a much stricter setting
(the reference) at the same parameter points:

    delta chi2 = (d - d_ref)^T C^-1 (d - d_ref),

with C^-1 the masked inverse covariance (the precision matrix). The
reference is the most expensive part of such a test, and it does not
depend on the candidates, nor on the MCMC defaults the tests select. A run
that changes only the MCMC defaults would otherwise compute the same
reference vectors again. This module stores them once and gives them back
when nothing that sets their numbers has changed.

The store. A folder of the project, tests/data_vector/references/, kept
in Git LFS (Git Large File Storage: git commits a small text "pointer"
and the server keeps the binary file):
  - one .npz file per entry, with the float64 vectors (one row per
    parameter point), the 0/1 mask of the retained data points and the
    SHA-256 digest of the precision matrix the vectors were scored with;
  - manifest.json, a plain-text table of every entry: the full setting,
    the digests of its key, the digest of its numbers and the script that
    wrote it.

The key of an entry has four parts. An entry is reused only when all
four parts are equal:
  1. the name: the likelihood or example and the step that writes it;
  2. the setting: the canonical digest of the full resolved numerical
     setting of the reference (the likelihood block after Cobaya filled
     every default, and the CAMB extra_args);
  3. the points: the digest of the parameter names and values of the
     evaluated points, in their order;
  4. the identity: the digest of every source file of the computation
     (the CosmoLike code, the project likelihood and interface, Cobaya,
     CAMB and the survey data; common.computation_sources_digest) and the
     digest of the model physics the setting does not hold (the params,
     prior and theory blocks). Test scripts, thread counts and timing
     records are not part of it: they do not change a computed number.

Reuse. lookup() returns an entry when the key matches exactly, the file
is the real file and not an LFS pointer (a clone without "git lfs pull"
holds only the pointer text, which starts with "version
https://git-lfs"), and the digest of the stored numbers equals the one of
the manifest. Anything else is a miss, and the caller computes the
reference again. The caller then checks the precision digest and the mask
against its own model (check_entry): a reused vector is scored only with
the precision it was computed with.

A test run (COCOA_TEST_RUN, see baseline_yamls.py) writes only into its
own folder: its new entries go into RUN/tests/data_vector/references/, a
store with its own manifest, and lookup() searches that store first and
the committed store second. publish_store() copies the entries of a run
store into the committed store (the developer's publish command).

Writing. save() writes the .npz and the manifest through a temporary file
and a rename, so an interrupted run never leaves half a file. Only MPI
rank 0 calls save(); the other ranks only read. Two runs of one project
never write at the same time (run_end_to_end.sh holds a project lock).

Records. Every lookup and every save is listed in the context
(context["used"]). Each test adds that list to its own record
(usage_lines() for a text record), so a reader sees which references a
result used and whether they were reused or computed in the run.

Reproducibility. A reused vector and a newly computed one agree to the
recorded noise of the computation (about 1e-11 in delta chi2 for TATT
between two processes), far below every limit of the tests; they are not
always identical bit for bit.
"""

import hashlib
import json
import os
from pathlib import Path
import zipfile

import numpy as np

from .common import computation_sources_digest, save_npz_deterministic


# The folder of the store inside a project's tests/ folder.
STORE_SUBFOLDER = os.path.join("data_vector", "references")
# The plain-text table of every entry, inside the store folder.
MANIFEST_NAME = "manifest.json"
# A Git LFS pointer file starts with these bytes. A clone without
# "git lfs pull" holds this short text in place of the binary file.
LFS_POINTER_PREFIX = b"version https://git-lfs"
# The text that replaces the Cocoa folder in every stored path, so a key
# computed on one machine matches the key of another checkout.
COCOA_PLACEHOLDER = "$ROOTDIR"
# The longest part of an entry's file name taken from its name; the file
# name ends with the first 16 hexadecimal digits of the key digest.
FILE_NAME_LENGTH = 60
# The errors of reading a damaged or truncated .npz (an .npz is a zip
# archive, so a cut file raises zipfile.BadZipFile): such a file is a miss,
# never a traceback.
READ_ERRORS = (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile)


def canonical_digest(
    value,  # dict, list or scalar to identify
):
    """Return the SHA-256 digest of a value written as JSON with sorted keys.

    sort_keys=True writes the keys of every dictionary in sorted order,
    so two dictionaries with the same entries give the same text and the
    same digest, whatever order they were built in. default=str writes a
    value JSON cannot store (a Path, for example) as its text.

    Arguments:
      value = the dictionary, list or scalar.

    Returns:
      the digest, 64 hexadecimal characters (str).
    """
    text = json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def portable(
    value,  # dict, list or scalar of a Cobaya input
    cocoa_root,  # the Cocoa folder of this checkout
):
    """Return a copy of a value with the Cocoa folder replaced by $ROOTDIR.

    Cobaya can write absolute paths into a resolved input (a data folder,
    a code folder). The key of an entry must not depend on where Cocoa is
    installed, so every text that contains the Cocoa folder (as given or
    with symbolic links resolved) gets COCOA_PLACEHOLDER in its place.
    numpy numbers become plain Python numbers, so the JSON text does not
    depend on the numpy type.

    Arguments:
      value = dictionary, list, tuple or scalar.
      cocoa_root = path of the Cocoa folder.

    Returns:
      the converted copy (tuples become lists, as JSON writes them).
    """
    roots = [str(cocoa_root), os.path.realpath(str(cocoa_root))]
    if isinstance(value, dict):
        result = {}
        for key in value:
            result[str(key)] = portable(value=value[key], cocoa_root=cocoa_root)
        return result
    if isinstance(value, (list, tuple)):
        result = []
        for item in value:
            result.append(portable(value=item, cocoa_root=cocoa_root))
        return result
    if isinstance(value, str):
        # a path inside a test run's folder first becomes its committed
        # name (baseline_yamls.stable_text), so the key does not change
        # from one run folder to the next
        from .baseline_yamls import stable_text
        text = stable_text(text=value)
        for root in roots:
            text = text.replace(root, COCOA_PLACEHOLDER)
        return text
    if isinstance(value, np.generic):
        # .item() turns a numpy scalar (np.float64, np.int64) into the
        # Python number with the same value
        return value.item()
    return value


def physics_digest(
    info,  # resolved Cobaya input of the model
    cocoa_root,  # the Cocoa folder of this checkout
):
    """Return the digest of the model physics that a setting dict does not hold.

    The setting of an entry holds the likelihood block and the CAMB
    extra_args. The params block (sampled and fixed parameters, derived
    expressions), the prior block and the other theory options also set
    the numbers, so they enter the identity of the entry.

    Arguments:
      info = the resolved Cobaya input (after cobaya.input.update_info).
      cocoa_root = path of the Cocoa folder.

    Returns:
      the digest, 64 hexadecimal characters (str).
    """
    theory = {}
    for name in info.get("theory", {}):
        options = dict(info["theory"][name] or {})
        # the CAMB extra_args are part of the setting, not of the physics
        options.pop("extra_args", None)
        theory[name] = options
    physics = {
        "params": info.get("params"),
        "prior": info.get("prior"),
        "theory": theory,
    }
    return canonical_digest(value=portable(value=physics, cocoa_root=cocoa_root))


def points_digest(
    points,  # list of {parameter name: value}, in evaluation order
):
    """Return the digest of the names and values of a list of points.

    The payload is the JSON text of the sorted names, then the values as
    little-endian float64 bytes, one row per point in the given order
    (the payload of common.focused_table_digest). Receipts that a point
    table may also hold (seeds, rejection counts) do not enter: only the
    numbers the model is evaluated at.

    Arguments:
      points = list of dictionaries; every point names the same
               parameters.

    Returns:
      the digest, 64 hexadecimal characters (str).

    Raises:
      ValueError when the list is empty or a point names other parameters.
    """
    if 0 == len(points):
        raise ValueError("A reference needs at least one point; the list is empty.")
    names = sorted(points[0])
    rows = []
    for index, point in enumerate(points):
        if sorted(point) != names:
            raise ValueError(
                f"Point {index} names {sorted(point)}, point 0 names {names}; "
                "every point of a reference must name the same parameters.")
        row = []
        for name in names:
            row.append(float(point[name]))
        rows.append(row)
    values = np.ascontiguousarray(rows, dtype="<f8")
    hasher = hashlib.sha256()
    hasher.update(json.dumps({"names": names}, sort_keys=True).encode())
    hasher.update(values.tobytes())
    return hasher.hexdigest()


def precision_digest(
    precision,  # masked inverse covariance, shape (n_data, n_data)
):
    """Return the digest of a precision matrix: its shape and float64 bytes.

    Arguments:
      precision = the masked inverse covariance (masked rows and columns
                  zero).

    Returns:
      the digest, 64 hexadecimal characters (str).
    """
    matrix = np.ascontiguousarray(precision, dtype="<f8")
    hasher = hashlib.sha256()
    hasher.update(str(matrix.shape).encode())
    hasher.update(matrix.tobytes())
    return hasher.hexdigest()


def mask_from_precision(
    precision,  # masked inverse covariance, shape (n_data, n_data)
):
    """Return the 0/1 mask of the retained data points of a precision matrix.

    CosmoLike sets the rows and columns of every masked data point of the
    masked inverse covariance to zero; a retained point has a positive
    diagonal entry. A test that does not read the mask of the likelihood
    itself gets it from the precision this way.

    Arguments:
      precision = the masked inverse covariance.

    Returns:
      int8 array (n_data,): 1 for a retained point, 0 for a masked one.
    """
    diagonal = np.diag(np.asarray(precision, dtype="float64"))
    return (0 != diagonal).astype("int8")


def payload_digest(
    vectors,  # float64 array (n_points, n_data)
    mask,  # 0/1 array (n_data,)
    precision_sha256,  # precision_digest() of the scoring precision
):
    """Return the digest of the numbers of an entry.

    The manifest stores this digest, so a stored file whose numbers were
    changed (or truncated) is recognized and computed again. It is a
    digest of the arrays, not of the .npz bytes, so the zip layout of the
    file never matters.

    Arguments:
      vectors = the reference vectors, one row per point.
      mask = the mask of the retained data points.
      precision_sha256 = digest of the precision the vectors belong to.

    Returns:
      the digest, 64 hexadecimal characters (str).
    """
    rows = np.ascontiguousarray(vectors, dtype="<f8")
    retained = np.ascontiguousarray(mask, dtype="int8")
    hasher = hashlib.sha256()
    hasher.update(str(rows.shape).encode())
    hasher.update(rows.tobytes())
    hasher.update(retained.tobytes())
    hasher.update(str(precision_sha256).encode())
    return hasher.hexdigest()


def make_context(
    path,  # folder of the store
    cocoa_root,  # the Cocoa folder of this checkout
    sources_sha256,  # common.computation_sources_digest of this checkout
    producer,  # the script that uses the store, relative to Cocoa
    recompute=False,  # True computes every reference again (--recompute-references)
    committed=None,  # a second store lookup() reads after path, or None
):
    """Return the state of one script's use of a store.

    Arguments:
      path = the store folder (it may not exist yet; save() creates it).
      committed = the committed store of a test run, which lookup()
                  searches when path has no entry with the key; save()
                  never writes it. None outside a test run.
      cocoa_root = path of the Cocoa folder.
      sources_sha256 = digest of every source file of the computation.
      producer = the script name written into the manifest, relative to
                 the Cocoa folder (never a path of this machine).
      recompute = True turns every lookup into a miss, so every reference
                  is computed again and its entry rewritten.

    Returns:
      dict {"path", "committed", "cocoa_root", "sources_sha256",
      "producer", "recompute", "used"}; "used" is the list of entries
      the script reused or wrote, filled by lookup() and save().
    """
    if committed is not None:
        committed = Path(committed)
    return {
        "path": Path(path),
        "committed": committed,
        "cocoa_root": Path(cocoa_root),
        "sources_sha256": sources_sha256,
        "producer": producer,
        "recompute": bool(recompute),
        "used": [],
    }


def open_store(
    tests_dir,  # the project's tests/ folder
    producer,  # path of the calling script (any form)
    recompute=False,  # True computes every reference again
):
    """Return the context of the project's store (make_context).

    The Cocoa folder is three levels above a project's tests/ folder
    (Cocoa/projects/<project>/tests). Hashing the computation sources
    reads every source file of CosmoLike, Cobaya and CAMB (a few
    seconds), so a script opens the store once.

    Arguments:
      tests_dir = the project's tests/ folder (u.TESTS_DIR).
      producer = path of the calling script; the manifest records it
                 relative to the Cocoa folder.
      recompute = True computes every reference again.

    Returns:
      the context dict of make_context().
    """
    tests = Path(tests_dir).resolve()
    cocoa_root = tests.parents[2]
    sources = computation_sources_digest(
        cocoa_root=cocoa_root,
        project=tests.parent.name,
    )
    relative = os.path.relpath(os.path.realpath(str(producer)),
                               os.path.realpath(str(cocoa_root)))
    # in a test run the run's own store takes the new entries and the
    # committed store is searched second; otherwise the committed store
    from .baseline_yamls import run_tests_dir

    path = tests / STORE_SUBFOLDER
    committed = None
    run = run_tests_dir()
    if run is not None:
        committed = path
        path = Path(run) / STORE_SUBFOLDER
    return make_context(
        path=path,
        cocoa_root=cocoa_root,
        sources_sha256=sources,
        producer=relative,
        recompute=recompute,
        committed=committed,
    )


def reference_key(
    context,  # the store context (open_store)
    name,  # likelihood or example name and the step that writes the entry
    setting,  # full resolved numerical setting of the reference
    points,  # list of {parameter name: value}, in evaluation order
    physics_sha256,  # physics_digest() of the model, or another digest of its physics
):
    """Return the key of one reference: its four parts and their digest.

    Arguments:
      context = the store context.
      name = text naming the likelihood or example and the step, for
             example "test_w0wa_accuracy/shear/lsst_y1.cosmic_shear/high".
      setting = the full resolved setting dict; paths inside the Cocoa
                folder are written with $ROOTDIR (portable()).
      points = the evaluated points.
      physics_sha256 = digest of the model physics outside the setting.

    Returns:
      dict {"name", "setting" (portable copy), "setting_sha256",
      "points_sha256", "identity" ({"computation_sources_sha256",
      "physics_sha256"}), "identity_sha256", "key_sha256", "reason"}.
      "reason" is filled by lookup().
    """
    setting_text = portable(value=setting, cocoa_root=context["cocoa_root"])
    identity = {
        "computation_sources_sha256": context["sources_sha256"],
        "physics_sha256": physics_sha256,
    }
    key = {
        "name": name,
        "setting": setting_text,
        "setting_sha256": canonical_digest(value=setting_text),
        "points_sha256": points_digest(points=points),
        "identity": identity,
        "identity_sha256": canonical_digest(value=identity),
        "reason": "",
    }
    key["key_sha256"] = canonical_digest(value={
        "name": key["name"],
        "setting_sha256": key["setting_sha256"],
        "points_sha256": key["points_sha256"],
        "identity_sha256": key["identity_sha256"],
    })
    return key


def read_manifest(
    path,  # folder of the store
):
    """Return the manifest of a store; an empty one when the file is absent.

    Arguments:
      path = the store folder.

    Returns:
      dict {"entries": {key_sha256: entry dict}}.

    Raises:
      ValueError when the file exists but is not a manifest (an LFS
      pointer of the manifest, or another JSON text).
    """
    manifest_path = Path(path) / MANIFEST_NAME
    if not manifest_path.is_file():
        return {"entries": {}}
    content = manifest_path.read_bytes()
    if content.startswith(LFS_POINTER_PREFIX):
        raise ValueError(
            f"{manifest_path} is a Git LFS pointer; the manifest is plain text "
            "and must not be stored in LFS (check the .gitattributes rule).")
    manifest = json.loads(content.decode())
    if not isinstance(manifest, dict) or not isinstance(manifest.get("entries"), dict):
        raise ValueError(f"{manifest_path} has no 'entries' table.")
    return manifest


def _entry_file_name(
    key,  # reference_key() result
):
    """Return the file name of an entry: its name made safe, then the key digest.

    Every character outside letters, digits, "-" and "." becomes "_", so
    the name never contains a folder separator.

    Arguments:
      key = the key of the entry.

    Returns:
      text such as "test_w0wa_accuracy_shear_lsst_y1.cosmic_shear_high-0123456789abcdef.npz".
    """
    characters = []
    for character in key["name"]:
        if character.isalnum() or character in "-.":
            characters.append(character)
        else:
            characters.append("_")
    stem = "".join(characters)[:FILE_NAME_LENGTH]
    return f"{stem}-{key['key_sha256'][:16]}.npz"


def _usage(
    context,  # the store context
    key,  # reference_key() result
    file_name,  # file name of the entry inside the store
    status,  # "reused" or "recomputed"
    folder=None,  # the store holding the entry; None = context["path"]
):
    """Append one line of use to context["used"] (the record of the step).

    Arguments:
      context = the store context.
      key = the key of the entry.
      file_name = the entry's file name.
      status = "reused" or "recomputed".
      folder = the store holding the entry (the committed store for an
               entry a test run reused from it); None = context["path"].

    Returns:
      nothing.
    """
    if folder is None:
        folder = context["path"]
    # a test run's store is named by the committed store's path
    # (baseline_yamls.stable_path), so the records of two runs agree
    from .baseline_yamls import stable_path

    folder = os.path.relpath(stable_path(os.path.realpath(str(folder))),
                             os.path.realpath(str(context["cocoa_root"])))
    context["used"].append({
        "file": os.path.join(folder, file_name),
        "name": key["name"],
        "key_sha256": key["key_sha256"],
        "setting_sha256": key["setting_sha256"],
        "points_sha256": key["points_sha256"],
        "identity_sha256": key["identity_sha256"],
        "status": status,
        "reason": key["reason"],
    })


def lookup(
    context,  # the store context
    key,  # reference_key() result
):
    """Return a stored entry with this key, or None when it must be computed.

    The checks, in order (the first that fails sets key["reason"] and
    returns None):
      1. --recompute-references was not given (context["recompute"]);
      2. the manifest holds the key digest, with the same four key parts;
      3. the entry's file exists and is not a Git LFS pointer;
      4. the file holds the same key digest, and the digest of its numbers
         (payload_digest) equals the manifest's.

    Arguments:
      context = the store context.
      key = the key of the reference.

    Returns:
      dict {"vectors" (float64 (n_points, n_data)), "mask" (int8
      (n_data,)), "precision_sha256", "file"} for a reused entry, or None.
      A reused entry is listed in context["used"]; check_entry() must
      then compare its precision digest and mask with the caller's model.
    """
    if context["recompute"]:
        key["reason"] = "--recompute-references"
        return None
    # the run's store first, then (in a test run) the committed store
    store = Path(context["path"])
    manifest = read_manifest(path=store)
    entry = manifest["entries"].get(key["key_sha256"])
    if entry is None and context.get("committed") is not None:
        store = context["committed"]
        manifest = read_manifest(path=store)
        entry = manifest["entries"].get(key["key_sha256"])
    if entry is None:
        key["reason"] = "no stored entry with this key"
        return None
    for part in ("name", "setting_sha256", "points_sha256", "identity_sha256"):
        if entry.get(part) != key[part]:
            key["reason"] = f"the manifest entry has another {part}"
            return None
    path = store / entry["file"]
    if not path.is_file():
        key["reason"] = f"{entry['file']} is missing"
        return None
    with open(path, "rb") as handle:
        head = handle.read(len(LFS_POINTER_PREFIX))
    if head.startswith(LFS_POINTER_PREFIX):
        key["reason"] = f"{entry['file']} is a Git LFS pointer (run git lfs pull)"
        return None
    try:
        with np.load(path, allow_pickle=False) as saved:
            vectors = np.array(saved["vectors"], dtype="float64")
            mask = np.array(saved["mask"], dtype="int8")
            precision_sha256 = str(saved["precision_sha256"])
            stored_key = str(saved["key_sha256"])
    except READ_ERRORS as error:
        key["reason"] = f"{entry['file']} cannot be read ({type(error).__name__})"
        return None
    if stored_key != key["key_sha256"]:
        key["reason"] = f"{entry['file']} holds another key"
        return None
    numbers = payload_digest(
        vectors=vectors,
        mask=mask,
        precision_sha256=precision_sha256,
    )
    if numbers != entry["payload_sha256"]:
        key["reason"] = f"{entry['file']}: its numbers differ from the manifest digest"
        return None
    key["reason"] = "the key, the file and the manifest digest match"
    _usage(
        context=context,
        key=key,
        file_name=entry["file"],
        status="reused",
        folder=store,
    )
    return {
        "vectors": vectors,
        "mask": mask,
        "precision_sha256": precision_sha256,
        "file": entry["file"],
    }


def check_entry(
    entry,  # lookup() result
    precision,  # the caller's masked inverse covariance
    mask,  # the caller's 0/1 mask of the retained data points
    count,  # number of points the caller evaluates
):
    """Check that a reused entry belongs to the caller's data and points.

    The key already holds the data files (through the computation
    identity); this check compares what the model of this run actually
    uses: the precision matrix, the mask and the number of points.

    Arguments:
      entry = the reused entry.
      precision = the precision matrix of the caller's model.
      mask = the mask of the caller's model (any 0/1 numeric array).
      count = the number of points (rows of the entry).

    Returns:
      nothing.

    Raises:
      ValueError naming the stored file, the part that differs and the
      corrective action (--recompute-references).
    """
    actual = precision_digest(precision=precision)
    if actual != entry["precision_sha256"]:
        raise ValueError(
            f"Stored reference {entry['file']}: its precision digest "
            f"{entry['precision_sha256']} differs from the model's {actual}. "
            "The store and the computation disagree; rerun with "
            "--recompute-references.")
    retained = np.asarray(mask).astype("int8")
    if not np.array_equal(retained, entry["mask"]):
        raise ValueError(
            f"Stored reference {entry['file']}: its mask differs from the "
            "model's mask; rerun with --recompute-references.")
    if entry["vectors"].shape != (count, retained.size):
        raise ValueError(
            f"Stored reference {entry['file']} holds vectors of shape "
            f"{entry['vectors'].shape}; the run needs ({count}, {retained.size}). "
            "Rerun with --recompute-references.")


def save(
    context,  # the store context
    key,  # reference_key() result
    vectors,  # float64 array (n_points, n_data)
    precision,  # masked inverse covariance the vectors are scored with
    mask,  # 0/1 array (n_data,) of the retained data points
):
    """Write one entry and its manifest line. Call it on MPI rank 0 only.

    The .npz goes through common.save_npz_deterministic (a temporary file,
    then a rename), and so does the manifest: an interrupted run leaves
    the previous complete files. The manifest is read again just before it
    is written, so the entries other steps wrote stay.

    Arguments:
      context = the store context.
      key = the key of the reference.
      vectors = the reference vectors, one row per point.
      precision = the precision matrix of the run.
      mask = the mask of the retained data points.

    Returns:
      the file name of the entry inside the store.

    Raises:
      ValueError when a vector is not finite, or the shapes of the
      vectors, the mask and the precision disagree.
    """
    rows = np.array(vectors, dtype="float64")
    retained = np.asarray(mask).astype("int8")
    if 2 != rows.ndim or rows.shape[1] != retained.size:
        raise ValueError(
            f"Reference {key['name']}: vectors of shape {rows.shape} and a mask "
            f"of {retained.size} entries; one row of {retained.size} values per "
            "point is required.")
    if np.shape(precision) != (retained.size, retained.size):
        raise ValueError(
            f"Reference {key['name']}: the precision has shape "
            f"{np.shape(precision)}, the mask {retained.size} entries.")
    if not np.isfinite(rows).all():
        raise ValueError(f"Reference {key['name']}: a vector has a nonfinite entry.")
    store = Path(context["path"])
    store.mkdir(parents=True, exist_ok=True)
    file_name = _entry_file_name(key=key)
    digest_of_precision = precision_digest(precision=precision)
    save_npz_deterministic(
        path=store / file_name,
        arrays={
            "vectors": rows,
            "mask": retained,
            "precision_sha256": np.array(digest_of_precision),
            "key_sha256": np.array(key["key_sha256"]),
        },
    )
    manifest = read_manifest(path=store)
    manifest["entries"][key["key_sha256"]] = {
        "name": key["name"],
        "file": file_name,
        "setting": key["setting"],
        "setting_sha256": key["setting_sha256"],
        "points_sha256": key["points_sha256"],
        "identity": key["identity"],
        "identity_sha256": key["identity_sha256"],
        "payload_sha256": payload_digest(
            vectors=rows,
            mask=retained,
            precision_sha256=digest_of_precision,
        ),
        "precision_sha256": digest_of_precision,
        "shape": list(rows.shape),
        "producer": context["producer"],
    }
    manifest_path = store / MANIFEST_NAME
    temporary = store / (MANIFEST_NAME + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(temporary, manifest_path)
    _usage(
        context=context,
        key=key,
        file_name=file_name,
        status="recomputed",
    )
    return file_name


def usage_lines(
    context,  # the store context
):
    """Return one text line per entry a step used, for a text record.

    Arguments:
      context = the store context.

    Returns:
      list of str, each "reference store: <file> <status> key <digest>
      (<reason>)"; empty when the step used no entry.
    """
    lines = []
    for used in context["used"]:
        lines.append(
            f"reference store: {used['file']} {used['status']} key "
            f"{used['key_sha256']} (setting {used['setting_sha256'][:16]}, points "
            f"{used['points_sha256'][:16]}, identity {used['identity_sha256'][:16]}; "
            f"{used['reason']})")
    return lines


def publish_store(
    run_store,  # the store of a test run (RUN/tests/data_vector/references)
    committed,  # the committed store (tests/data_vector/references)
):
    """Copy every entry of a run's store into the committed store.

    Each entry's .npz is copied, then the committed manifest is read
    again and the run's entries are added to it (an entry with the same
    key is replaced), and the manifest is written through a temporary
    file and a rename. Entries of the committed store that the run did
    not write stay.

    Arguments:
      run_store = the run's store folder.
      committed = the committed store folder.

    Returns:
      the list of the files written (str), the manifest last; empty when
      the run's store has no entry.
    """
    import shutil

    run_manifest = read_manifest(path=run_store)
    if not run_manifest["entries"]:
        return []
    committed = Path(committed)
    committed.mkdir(parents=True, exist_ok=True)
    written = []
    for key_sha256 in sorted(run_manifest["entries"]):
        name = run_manifest["entries"][key_sha256]["file"]
        shutil.copyfile(Path(run_store) / name, committed / name)
        written.append(str(committed / name))
    manifest = read_manifest(path=committed)
    for key_sha256 in sorted(run_manifest["entries"]):
        manifest["entries"][key_sha256] = run_manifest["entries"][key_sha256]
    manifest_path = committed / MANIFEST_NAME
    temporary = committed / (MANIFEST_NAME + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(temporary, manifest_path)
    written.append(str(manifest_path))
    return written


def verify_store(
    path,  # folder of the store
):
    """Check every manifest entry against its file, without any model.

    Arguments:
      path = the store folder.

    Returns:
      (checked, problems): the number of entries whose file holds the
      manifest's numbers, and a list of text lines, one per entry that
      would not be reused (missing file, LFS pointer, other numbers) and
      one per .npz file the manifest does not list. A file that cannot
      be read (damaged or truncated) is listed, not raised.

    Raises:
      ValueError when the manifest itself cannot be read (read_manifest).
    """
    store = Path(path)
    manifest = read_manifest(path=store)
    checked = 0
    problems = []
    listed = set()
    for key_sha256 in sorted(manifest["entries"]):
        entry = manifest["entries"][key_sha256]
        listed.add(entry["file"])
        file_path = store / entry["file"]
        if not file_path.is_file():
            problems.append(f"{entry['file']}: missing")
            continue
        with open(file_path, "rb") as handle:
            head = handle.read(len(LFS_POINTER_PREFIX))
        if head.startswith(LFS_POINTER_PREFIX):
            problems.append(f"{entry['file']}: a Git LFS pointer (run git lfs pull)")
            continue
        # a damaged or truncated file is listed, as lookup() treats it
        # as a miss; it is not an error of the check
        try:
            with np.load(file_path, allow_pickle=False) as saved:
                numbers = payload_digest(
                    vectors=saved["vectors"],
                    mask=saved["mask"],
                    precision_sha256=str(saved["precision_sha256"]),
                )
                stored_key = str(saved["key_sha256"])
        except READ_ERRORS as error:
            problems.append(f"{entry['file']}: cannot be read ({type(error).__name__})")
            continue
        if stored_key != key_sha256 or numbers != entry["payload_sha256"]:
            problems.append(f"{entry['file']}: its key or numbers differ from the manifest")
            continue
        checked += 1
    if store.is_dir():
        for file_path in sorted(store.glob("*.npz")):
            if file_path.name not in listed:
                problems.append(f"{file_path.name}: not listed in {MANIFEST_NAME}")
    return checked, problems
