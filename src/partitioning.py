"""Balanced geometric partitioning of root-owned first-order tetrahedra.

Only partition construction is serial; DOLFINx distributes and solves the mesh
in parallel. Shared-facet ghost destinations are explicitly provided.
"""
import numpy as np


def destinations(cells, points, nparts):
    cells = np.asarray(cells, dtype=np.int64).reshape(-1, 4)
    n = len(cells)
    if n == 0:
        return np.empty(0, np.int32), np.zeros(1, np.int32), np.zeros(nparts, np.int64), 0
    if nparts < 1 or n < nparts:
        raise ValueError("Need at least one tetrahedron per partition")
    if cells.min() < 0 or cells.max() >= len(points):
        raise ValueError("Invalid global vertex indices")
    centers = points[cells].mean(axis=1)
    owner = np.empty(n, dtype=np.int32)

    def split(ids, first, count):
        if count == 1:
            owner[ids] = first
            return
        axis = int(np.argmax(np.ptp(centers[ids], axis=0)))
        ids = ids[np.argsort(centers[ids, axis], kind="stable")]
        left = count // 2
        cut = len(ids) * left // count
        split(ids[:cut], first, left)
        split(ids[cut:], first + left, count - left)

    split(np.arange(n), 0, nparts)
    # On each shared facet, send both adjacent cells to each other's owners.
    ghosts = [set() for _ in range(n)]
    faces = {}
    closed = set()
    cuts = 0
    for i, tet in enumerate(cells):
        a,b,c,d = map(int,tet)
        for face in ((a,b,c),(a,b,d),(a,c,d),(b,c,d)):
            key = tuple(sorted(face))
            if key in closed:
                raise ValueError("Non-manifold tetrahedral facet")
            j = faces.pop(key, None)
            if j is None:
                faces[key] = i
            else:
                closed.add(key)
                if owner[i] != owner[j]:
                    ghosts[i].add(int(owner[j]))
                    ghosts[j].add(int(owner[i]))
                    cuts += 1
    offsets = np.empty(n+1, dtype=np.int32)
    offsets[0] = 0
    offsets[1:] = np.cumsum([1+len(g) for g in ghosts], dtype=np.int64)
    dest = np.empty(int(offsets[-1]), dtype=np.int32)
    for i,g in enumerate(ghosts):
        dest[offsets[i]:offsets[i+1]] = [int(owner[i]), *sorted(g)]
    return dest, offsets, np.bincount(owner, minlength=nparts), cuts


def geometric_partitioner(comm, nparts, cell_types, topo):
    from dolfinx import graph, mesh
    from dolfinx.io import gmsh as dgmsh
    import gmsh

    print(f"[rank {comm.rank}] geometric partition callback entered", flush=True)
    if len(cell_types) != 1 or cell_types[0] != mesh.CellType.tetrahedron:
        raise ValueError("This partitioner supports first-order tetrahedra only")
    cells = np.asarray(topo[0], dtype=np.int64).reshape(-1, 4)
    if len(cells):
        # read_from_msh supplies all cells and coordinates on input rank 0.
        # Gmsh importer numbers vertices in the same zero-based order.
        if not gmsh.isInitialized():
            raise RuntimeError("Root-owned Gmsh input required")
        points = dgmsh.extract_geometry(gmsh.model)
    else:
        points = np.empty((0,3))
    dest, offsets, counts, cuts = destinations(cells, points, nparts)
    if len(cells):
        print(f"Partition owned cells: {counts.tolist()}; cut facets: {cuts}", flush=True)
    print(f"[rank {comm.rank}] partition callback returning", flush=True)
    return graph.adjacencylist(dest, offsets)._cpp_object
