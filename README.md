# Phase-change materials for battery thermal management

A three-dimensional finite-element model of passive thermal management of a cylindrical battery using phase-change materials (PCMs). The study examines how latent heat storage and buoyancy-driven liquid motion affect battery temperature, and how PCM selection, geometry, heating duty and exterior heat transfer alter the thermal response.

![Battery temperature, melt interface and velocity section](results/figures/battery_melting_and_convection.png)

Reference annular cell at 36 min. The orange surface in the cutaway represents the half-liquid interface. The longitudinal section uses the exported velocity magnitude and in-plane projected streamlines; the latter are not three-dimensional trajectories.

## Numerical model

The battery is represented by a homogenized anisotropic thermal solid. The PCM and battery share a conforming tetrahedral mesh generated with Gmsh. A continuous temperature space couples heat transfer across the material interfaces. The reference model has an 18 mm diameter, 65 mm long cell, 5 mm PCM clearances, 25 °C initial and ambient temperature, prescribed heat generation and exterior convective heat rejection. No separate enclosure is present in the reference case; the geometry generator also supports an optional enclosure.

The PCM enthalpy is the integral of the sensible heat capacity plus the latent heat multiplied by the liquid fraction. The liquid fraction varies continuously across a prescribed melting interval. The thermal equation is discretized using backward Euler and continuous piecewise-linear finite elements, with enthalpy differences evaluated at quadrature points. The momentum model uses the Boussinesq approximation, mushy-zone resistance, and a Taylor–Hood P2/P1 velocity–pressure discretization with semi-implicit convection. Flow is restricted to the PCM domain.

The algorithm at each time step is:

1. Integrate the prescribed heat input over the step and solve the nonlinear enthalpy equation with the previous velocity field.
2. Check nonlinear convergence and the discrete energy balance; restore the prior state and reduce the step if the thermal acceptance checks fail.
3. Assemble and solve the restricted momentum system. Eliminate inactive and constrained degrees of freedom and fix one pressure reference. Symmetrically scale the retained system before solution.
4. Commit the temperature and velocity, advance time, and write scalar diagnostics and periodic field snapshots.

DOLFINx assembles the distributed forms; PETSc provides the nonlinear and linear solvers. The default flow backend selection prefers an available direct solver (MUMPS, then SuperLU_DIST) before falling back to a Schur field-split method. The geometric partitioner distributes tetrahedra and shared-facet ghost cells across MPI ranks. See [REPOSITORY.md](REPOSITORY.md) for the code layout.

## Installation

The implementation uses the DOLFINx 0.11 API, real-valued PETSc, a consistent MPI installation, parallel HDF5, the Gmsh Python API and a C/C++ toolchain for form compilation. The original simulations used Linux with DOLFINx/Basix 0.11.0, PETSc 3.26.0, Open MPI 5.0.10 and Gmsh 4.15.2. These versions describe the original environment, not a requirement to use that distribution or MPI vendor.

On Linux and macOS, a practical starting point is a conda-forge environment:

```bash
conda env create -f environment.yml
conda activate pcm-battery
```

On Windows, use a Linux environment through WSL2 and follow the same instructions there. Native Windows execution with PETSc is not established for this code. Existing system installations, Spack installations and compatible FEniCSx containers can also be used; see the [FEniCSx installation guide](https://fenicsproject.org/download/) and [DOLFINx documentation](https://docs.fenicsproject.org/dolfinx/v0.11.0/). Use a single compatible MPI/PETSc/HDF5 stack rather than mixing libraries from different installations. A real-valued PETSc build with MUMPS is recommended; the alternative solver backends may have different memory and convergence behaviour. The supplied conda environment is an installation recipe, not a tested cross-platform lockfile.

For analysing existing scalar data and fields without running the FEM solver, only NumPy, SciPy, pandas, Matplotlib, h5py and PyYAML are needed. All commands below are run from the repository root in the selected environment.

## Reproduction

Run the reference configuration using the original tagged mesh:

```bash
python campaign.py --study reference --ranks 8
```

The equivalent individual-simulation interface is:

```bash
mpirun -np 8 python run.py cases/reference.yaml --mesh data/meshes/annular_2p0mm.msh --output runs/reference
```

Omit `--mesh` and choose a new output directory to generate a new mesh. The seven supplied meshes are deduplicated copies of the meshes used in the completed studies, so reproduction does not depend on matching a new Gmsh meshing run.

```bash
# List named cases and study groups
python campaign.py --list

# Reproduce all 36 completed battery simulations (including two shorter studies)
python campaign.py --study all --ranks 8

# Analytical conduction and Stefan benchmarks
python campaign.py --study verification --ranks 8

# Analyse the generated histories and fields; write principal figures and provenance
python postprocess.py
```

The cases are defined by `cases/reference.yaml`, `cases/studies.yaml` and `cases/benchmarks.yaml`. `--study` also accepts a named case or group such as `materials`, `load`, `mechanisms`, `geometry`, `operating_conditions`, `refinement` or `numerical_sensitivity`. Matched comparisons require the relevant reference cases. The complete battery campaign is computationally expensive; choose the rank count for the available CPU and memory. The original rank counts, where recorded, are listed in `results/provenance.json`. The runner uses one thread per MPI rank. A different MPI launcher or launcher options can be supplied with `--mpi`. Completed matching runs are skipped; existing incomplete directories are not overwritten. Use `--output` to choose a separate run directory. There is no checkpoint restart within a run. The post-processor reads `runs/` by default, writes to a fresh `analysis/` directory, and supports `--results`, `--output` and `--no-fields`.

The experimental cavity benchmark is deliberately separate:

```bash
python campaign.py --study validation --ranks 8
```

This reproduces the attempted Faden cavity configuration, **not a validated solution**. It may fail. Its available measurement-time samples can be analysed with `python postprocess.py --output analysis_validation` even when the run has not completed. The supplied experimental arrays are from the published dataset; see [data/README.md](data/README.md). The failed zero-streamline-diffusion battery case is also retained as `--study streamline_diffusion_0` and excluded from the default battery campaign.

## Results

[Selected results](results/README.md) contains six principal figures, a consolidated simulation summary and accepted-step histories, analytical verification errors, grid-convergence estimates and provenance. Raw HDF5/XDMF fields, intermediate figures, and solver logs are not committed; they are generated by the reproduction commands. Two intentionally shorter time-step studies are distinguished from the full one-hour studies. Numerical results are calculated from simulation outputs, not specified in the analysis script.

## Limitations and known numerical issues

- The thermal formulation agrees with the analytical sensible-heat and one-phase Stefan solutions. The finest Stefan case has a final front error of approximately 0.051%. These refinements change axial spacing, time step and melting interval together; they do not establish an isolated spatial convergence order. An independent manufactured momentum solution has not been tested.
- The battery temperature is not mesh-independent. The conditional fine-grid temperature GCI is about 6.19 K, with no established asymptotic regime. Changing the streamline diffusion coefficient from 0.25 to 0.50 changes the final temperature by approximately 2.09 K. Removing it caused a nonlinear failure. Material, thickness and load comparisons are screening results, not certified engineering limits.
- **Experimental validation failed.** Two attempts at the Faden et al. (2019) cavity benchmark developed spurious velocity spikes and stopped before the prescribed four hours, at about 13,419 s and 9,111 s. The first attempt also overpredicted melting against the measured fronts. The original benchmark implementation and comparison procedure are retained; no claim of successful validation is made. The other proposed cavity refinements were not completed and are not in the default studies.
- The staggered first-order thermal–momentum coupling uses a lagged advecting velocity. Taylor–Hood elements enforce incompressibility weakly. Large or localized spurious velocity peaks occur in some parameter regimes, particularly the narrow melting interval. A converged linear solve does not ensure a physically credible flow field; momentum failures do not have the same adaptive recovery as rejected thermal steps.
- PCM properties are simplified; phase-specific heat capacities and conductivities are interpolated across the melting interval. The alternative alkane property sets are screening approximations, and doubled conductivity is hypothetical. Density changes on melting, free-surface motion and shrinkage are not resolved. The Faden acrylic-wall properties and exterior insulation are model assumptions.
- The cell model prescribes heat generation and does not solve electrochemistry, electrical coupling, ageing or thermal runaway. Interfaces have ideal thermal contact; radiation and detailed external airflow are not resolved. The selected 40 °C criterion is a study threshold, not a manufacturer-rated operating limit.
- The pressure gauge assumes a connected PCM region. The sparse momentum matrices and factorization can require substantial RAM; the 10 mm clearance attempt was interrupted by memory exhaustion and is not part of the completed comparisons. Exported visualization velocities are interpolated to P1; native nodal velocity diagnostics are distinct from the exported fields. No checkpointing is implemented.

## References

- Drake et al., *Measurement of anisotropic thermophysical properties of cylindrical Li-ion cells*, Journal of Power Sources 252 (2014), 298–304. [doi:10.1016/j.jpowsour.2013.11.107](https://doi.org/10.1016/j.jpowsour.2013.11.107).
- Faden et al., *Review of Thermophysical Property Data of Octadecane for Phase-Change Studies*, Materials 12 (2019), 2974. [doi:10.3390/ma12182974](https://doi.org/10.3390/ma12182974).
- Vélez et al., *Temperature-dependent thermal properties of solid/liquid phase change even-numbered n-alkanes: n-Hexadecane, n-octadecane and n-eicosane*, Applied Energy 143 (2015), 383–394. [doi:10.1016/j.apenergy.2015.01.054](https://doi.org/10.1016/j.apenergy.2015.01.054).
- Queimada et al., *Viscosity and Liquid Density of Asymmetric Hydrocarbon Mixtures*, International Journal of Thermophysics 24 (2003), 1221–1239. [doi:10.1023/A:1026142932619](https://doi.org/10.1023/A:1026142932619).
- Faden et al., *Velocity field and phase boundary measurements during melting of n-octadecane in a cubical test cell*, International Journal of Heat and Mass Transfer 135 (2019), 104–114. [doi:10.1016/j.ijheatmasstransfer.2019.01.056](https://doi.org/10.1016/j.ijheatmasstransfer.2019.01.056). [Experimental dataset](https://doi.org/10.17632/vwfy4csbcs.1) (CC BY 4.0).
