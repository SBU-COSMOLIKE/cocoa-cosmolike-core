"""Distribute independent data-vector rows among MPI evaluation workers.

An evaluation job computes one numerical setting at an ordered point bank.
When there are fewer settings than MPI ranks, split each job into strided
point groups. Every group gets the same warm-up point. The returned arrays
put each vector and timing pair back at its original point-bank index.
"""

from pathlib import Path

import numpy as np


def evaluate_row_jobs(
    jobs,  # evaluate() keyword dictionaries with ordered nonempty rows
    mpi_comm,  # MPI communicator, or None for serial execution
    run_jobs,  # callable that evaluates a job list, such as evaluate_all
):
    """Evaluate jobs with enough row groups to occupy available MPI ranks.

    The unsplit path keeps the caller's original worker count and files.
    On the split path each rank evaluates at most one group. Only rank
    zero reads the temporary results. It restores the original row order,
    writes the complete files and distributes the results to the ranks.

    Arguments:
      jobs = ordered evaluate() keyword dictionaries, each with rows and target.
      mpi_comm = MPI communicator, or None for one process.
      run_jobs = callable accepting (jobs, mpi_comm, root_only) returning results in
                 job order; every result has vectors, costs, mask, precision
                 and readback arrays.

    Returns:
      A list of complete evaluation results in the original job order.

    Raises:
      ValueError when inputs, row coverage, shapes or survey setup differ.
    """
    if not jobs:
        return run_jobs(jobs=jobs, mpi_comm=mpi_comm)
    targets = set()
    for job in jobs:
        target = Path(job['target'])
        if target in targets:
            raise ValueError(
                f'Evaluation target {target} is repeated; require one file per '
                'setting and choose distinct target paths'
            )
        targets.add(target)
        if not job['rows']:
            raise ValueError(
                f'Evaluation target {target} has zero rows; require at least one '
                'point per setting and provide a nonempty point bank'
            )
    size = 1 if mpi_comm is None else mpi_comm.Get_size()
    if 1 == size or size <= len(jobs):
        return run_jobs(jobs=jobs, mpi_comm=mpi_comm)

    expanded = []
    groups = []
    base_parts = size // len(jobs)
    extra_parts = size % len(jobs)
    for job_index, job in enumerate(jobs):
        rows = job['rows']
        parts = base_parts
        if job_index < extra_parts:
            parts += 1
        parts = min(parts, len(rows))
        slices = []
        for part in range(parts):
            indices = list(range(part, len(rows), parts))
            chunk_rows = []
            for index in indices:
                chunk_rows.append(rows[index])
            target = Path(job['target'])
            chunk_target = target.with_name(
                f'{target.stem}_part{part}{target.suffix}'
            )
            chunk_job = dict(job)
            chunk_job['rows'] = chunk_rows
            chunk_job['target'] = chunk_target
            chunk_job['warmup'] = job.get('warmup', rows[-1])
            expanded.append(chunk_job)
            slices.append((indices, len(expanded) - 1))
        groups.append(slices)
    complete = None
    error = None
    try:
        measured = run_jobs(jobs=expanded, mpi_comm=mpi_comm, root_only=True)
        if 0 == mpi_comm.Get_rank():
            complete = _join_row_jobs(jobs=jobs, groups=groups, measured=measured)
            for job, result in zip(jobs, complete, strict=True):
                np.savez_compressed(job["target"], **result)
            for job in expanded:
                job["target"].unlink()
                job["target"].with_suffix(".json").unlink()
    except Exception as caught:
        error = f"rank {mpi_comm.Get_rank()}: {type(caught).__name__}: {caught}"
    errors = mpi_comm.allgather(error)
    if any(errors):
        raise RuntimeError("; ".join(message for message in errors if message))
    return mpi_comm.bcast(complete, root=0)


def _join_row_jobs(
    jobs,  # settings and their complete banks
    groups,  # original row indices and worker result index for each part
    measured,  # rank results read once on rank zero
):
    """Verify the numerical setup and restore each point to its original row."""
    complete = []
    for job_index, job in enumerate(jobs):
        rows = job['rows']
        slices = groups[job_index]
        first = measured[slices[0][1]]
        if first['vectors'].ndim != 2:
            raise ValueError(
                f'{job["target"]}: first part has vectors {first["vectors"].shape}; '
                'require a 2-D array of rows and retained bins, then repeat '
                'the evaluation'
            )
        width = first['vectors'].shape[1]
        vectors = np.empty((len(rows), width), dtype=first['vectors'].dtype)
        costs = np.empty((len(rows), 2), dtype=first['costs'].dtype)
        filled = np.zeros(len(rows), dtype=bool)
        for indices, measured_index in slices:
            result = measured[measured_index]
            vector_shape = (len(indices), width)
            if result['vectors'].shape != vector_shape:
                raise ValueError(
                    f'{job["target"]}: part has vectors {result["vectors"].shape}; '
                    f'require {vector_shape} and repeat the evaluation'
                )
            cost_shape = (len(indices), 2)
            if result['costs'].shape != cost_shape:
                raise ValueError(
                    f'{job["target"]}: part has costs {result["costs"].shape}; '
                    f'require {cost_shape} and repeat the evaluation'
                )
            for key in ('mask', 'precision', 'readback'):
                if not np.array_equal(result[key], first[key]):
                    raise ValueError(
                        f'{job["target"]}: parts differ in {key}; require the same '
                        'survey and numerical setup on every rank, then repeat '
                        'the evaluation'
                    )
            for position, index in enumerate(indices):
                if filled[index]:
                    raise ValueError(
                        f'{job["target"]}: point-bank row {index} was evaluated '
                        'twice; require one result per row and repeat the evaluation'
                    )
                vectors[index] = result['vectors'][position]
                costs[index] = result['costs'][position]
                filled[index] = True
        if not filled.all():
            missing = np.flatnonzero(~filled).tolist()
            raise ValueError(
                f'{job["target"]}: point-bank rows {missing} were not evaluated; '
                'require one result per row and repeat the evaluation'
            )
        result = dict(first)
        result['vectors'] = vectors
        result['costs'] = costs
        complete.append(result)

    return complete
