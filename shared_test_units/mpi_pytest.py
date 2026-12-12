"""Divide a fiducial pytest run without separating tests that share a model."""


def class_owners(
    parents,  # enclosing class or module of each selected pytest item
    size,  # MPI rank count
):
    """Assign the largest groups first and return one owner per test in input order."""
    from collections import Counter

    counts = Counter(parents)
    load = [0] * size
    owners = {}
    for group, count in counts.most_common():
        rank = min(range(size), key=load.__getitem__)
        owners[group] = rank
        load[rank] += count
    return [owners[group] for group in parents]


def distribute_classes(
    config,  # pytest configuration
    items,  # selected pytest items, modified in place
    comm,  # MPI communicator
):
    """Keep each class on one rank, including its setup, state checks and writers.

    Module-level functions stay together because they can share a fixture.
    A different collection on one rank could duplicate a record or omit it.
    """
    import pytest

    ids = [item.nodeid for item in items]
    if any(other != ids for other in comm.allgather(ids)):
        raise pytest.UsageError("MPI ranks collected different fiducial tests.")
    owners = class_owners(
        parents=[item.parent.nodeid for item in items],
        size=comm.Get_size(),
    )
    rank = comm.Get_rank()
    if 0 == rank:
        counts = [owners.count(worker) for worker in range(comm.Get_size())]
        print(f"Fiducial tests per rank: {counts}", flush=True)
    local = []
    others = []
    for item, owner in zip(items, owners, strict=True):
        if rank == owner:
            local.append(item)
        else:
            others.append(item)
    if items and not local:
        # Pytest treats an empty collection as a failure. This rank has
        # no work only because other ranks own every selected fixture.
        pytest.exit("No additional fiducial classes for this rank", returncode=0)
    config.hook.pytest_deselected(items=others)
    items[:] = local
