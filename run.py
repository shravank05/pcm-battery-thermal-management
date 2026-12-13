#!/usr/bin/env python3
"""Run a new case without overwriting existing results."""
import argparse
import shutil
import sys
import traceback
from pathlib import Path
from mpi4py import MPI


def main(c):
    import yaml
    from dolfinx.io import gmsh as dgmsh
    from src.geometry import generate
    from src.solver import run
    from src.partitioning import geometric_partitioner

    p=argparse.ArgumentParser()
    p.add_argument('case',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mesh',type=Path,help='Reuse tagged Gmsh mesh')
    p.add_argument('--mesh-only',action='store_true')
    p.add_argument('--partitioner',choices=['geometric','default'],default='geometric')
    a=p.parse_args()
    out=a.output.resolve()
    cfg=None
    error=None
    if c.rank==0:
        try:
            cfg=yaml.safe_load(a.case.read_text())
            out.mkdir(parents=True,exist_ok=False)
            shutil.copy2(a.case,out/'case.yaml')
            if a.mesh:
                shutil.copy2(a.mesh,out/'mesh.msh')
            else:
                generate(cfg,out/'mesh.msh')
        except Exception as exc:
            error=repr(exc)
    error=c.bcast(error,root=0)
    if error:
        raise RuntimeError(error)
    cfg=c.bcast(cfg,root=0)
    if not a.mesh_only:
        if c.rank==0:
            print(f'Importing mesh with {a.partitioner} partitioner',flush=True)
        part=geometric_partitioner if a.partitioner=='geometric' else None
        data=dgmsh.read_from_msh(str(out/'mesh.msh'),c,rank=0,gdim=3,partitioner=part)
        if c.rank==0:
            print('Distributed mesh import complete',flush=True)
        run(data,cfg,out)


if __name__=='__main__':
    comm=MPI.COMM_WORLD
    try:
        main(comm)
    except Exception:
        print(f'[PCM rank {comm.rank}] Fatal error:',file=sys.stderr,flush=True)
        traceback.print_exc()
        sys.stderr.flush()
        comm.Abort(1)
