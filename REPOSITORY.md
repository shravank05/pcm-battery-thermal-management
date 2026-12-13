# Repository structure

```text
.
├── run.py                     Single battery simulation
├── campaign.py                Named studies and sequential MPI execution
├── verify.py                  Analytical slab and experimental cavity benchmarks
├── postprocess.py             Numerical analysis, comparisons and figures
├── postprocessing.yaml        Plot settings and analytical model parameters
├── environment.yml            Suggested dependency environment
├── src/
│   ├── __init__.py
│   ├── geometry.py            Conformal Gmsh geometry and material/boundary tags
│   ├── materials.py           Phase fraction, sensible heat and enthalpy law
│   ├── solver.py              Thermal and momentum weak forms, transient loop, diagnostics
│   ├── momentum.py            Restricted PETSc system, equilibration and solution
│   ├── flow_utils.py          Mixed-space maps, active DOFs and sparse row norms
│   └── partitioning.py        Geometric partition and ghost-cell destinations
├── cases/
│   ├── reference.yaml         Base battery model and numerical settings
│   ├── studies.yaml           Named parameter variations and original mesh references
│   └── benchmarks.yaml        Analytical and cavity case parameters
├── data/
│   ├── meshes/                Seven distinct tagged meshes used in completed studies
│   ├── experimental_reference.npz
│   └── README.md              Material and experimental data sources
├── tests/
│   └── test_numerics.py       Focused phase-law, DOF, algebra and partition tests
└── results/
    ├── figures/               Six selected figure compositions
    ├── simulation_summary.csv
    ├── thermal_histories.csv
    ├── verification_errors.csv
    ├── grid_convergence.csv
    ├── provenance.json
    └── README.md
```

`run.py` creates or imports the mesh, distributes it and calls `src/solver.py`. `campaign.py` resolves complete configurations from the YAML files and invokes either `run.py` or `verify.py` with MPI. The benchmark code shares the production phase law and restricted momentum implementation; it has separate thermal boundary conditions, analytical solutions and reaction-based energy accounting. `postprocess.py` reconstructs energy balances, groups comparable cases using the resolved parameters and mesh hashes, evaluates refinement errors, compares experimental samples, integrates exported fields and renders the principal figures.

Generated directories are kept outside the published results: `runs/` contains resolved configurations, scalar histories, meshes, XDMF/HDF5 fields, and logs; `analysis/` contains figures, component numerical data, metadata and audit records. Both are ignored by Git. The numerical implementation is retained; the campaign and analysis entry points organize its use rather than change its physical formulation.
