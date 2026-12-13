"""Mixed-space DOF maps, active-region constraints and CSR row norms."""
import numpy as np


def collapse_map(maps, child_size, parent_size, name):
    # DOLFINx 0.11 returns a list of maps (one per cell type), not a flat map.
    if not isinstance(maps, (tuple, list)) or len(maps) != 1:
        raise ValueError(f'{name}: expected one collapse map for tetrahedra')
    a = np.ascontiguousarray(maps[0], dtype=np.int32)
    if a.ndim != 1 or a.size != child_size:
        raise ValueError(f'{name}: map shape {a.shape}, expected ({child_size},)')
    if a.size and (a.min() < 0 or a.max() >= parent_size or np.unique(a).size != a.size):
        raise ValueError(f'{name}: invalid or duplicate parent indices')
    return a


def combine_pairs(*pairs):
    """Merge two-array BC mappings without separating corresponding indices."""
    arrays = []
    for pair in pairs:
        a = np.asarray(pair, dtype=np.int32)
        if a.ndim != 2 or a.shape[0] != 2:
            raise ValueError(f'Expected two paired DOF arrays, got {a.shape}')
        arrays.append(a)
    a = np.unique(np.concatenate(arrays, axis=1), axis=1)
    if np.unique(a[0]).size != a.shape[1]:
        raise ValueError('Inconsistent collapsed DOF correspondence')
    return tuple(np.ascontiguousarray(row, dtype=np.int32) for row in a)


def union_ids(chunks):
    return np.unique(np.concatenate([np.asarray(x, dtype=np.int64).reshape(-1) for x in chunks])) if len(chunks) else np.empty(0, dtype=np.int64)


def classify_local(gids, vmap, pmap, active, solid, wall, gauge):
    gids = np.asarray(gids)
    vmap = np.asarray(vmap, dtype=np.int32)
    pmap = np.asarray(pmap, dtype=np.int32)
    if not np.array_equal(np.sort(np.r_[vmap, pmap]), np.arange(gids.size)):
        raise ValueError('Mixed-space maps do not partition parent DOFs')
    v = gids[vmap]
    p = gids[pmap]
    freev = vmap[np.isin(v, active) & ~np.isin(v, solid) & ~np.isin(v, wall)]
    freep = pmap[np.isin(p, active) & (p != gauge)]
    free = np.sort(np.r_[freev, freep]).astype(np.int32)
    fixed = np.setdiff1d(np.arange(gids.size, dtype=np.int32), free)
    return free, fixed


def reduced_indices(free, vmap, pmap, owned):
    """Local reduced vector positions, in the same order as the parallel IS."""
    f = np.asarray(free, dtype=np.int32)
    if f.ndim != 1 or np.any(np.diff(f) <= 0) or np.any(f < 0):
        raise ValueError('Free DOFs must be sorted unique nonnegative indices')
    f = f[f < owned]
    v = np.flatnonzero(np.isin(f, vmap)).astype(np.int32)
    p = np.flatnonzero(np.isin(f, pmap)).astype(np.int32)
    if not np.array_equal(np.sort(np.r_[v, p]), np.arange(f.size)):
        raise ValueError('Reduced fields do not partition owned free DOFs')
    return f, v, p


def csr_row_max(indptr, values):
    counts=np.diff(indptr)
    rows=np.repeat(np.arange(len(counts)),counts)
    out=np.zeros(len(counts))
    np.maximum.at(out,rows,np.abs(values))
    return out


def csr_row_l2(indptr, values):
    counts=np.diff(indptr)
    rows=np.repeat(np.arange(len(counts)),counts)
    return np.sqrt(np.bincount(rows,weights=np.abs(values)**2,minlength=len(counts)))
