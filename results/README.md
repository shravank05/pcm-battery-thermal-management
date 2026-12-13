# Selected results

The figures below are from completed numerical simulations and analytical benchmarks. The underlying battery scalar histories are consolidated in `thermal_histories.csv`; `simulation_summary.csv` contains the derived quantities for each named run. The `dataset_class` column distinguishes full-duration cases and intentionally shorter time-step studies. `verification_errors.csv` contains the analytical error measurements, and `grid_convergence.csv` reports conditional GCI estimates. `provenance.json` records original inputs, configuration and mesh hashes, figure components and rendering settings. Raw fields can be regenerated from the supplied configurations and meshes; no failed or interrupted simulations are included in these figures.

## Melting and flow

![Melting progression](figures/melting_progression.png)

Longitudinal temperature sections of the temporally refined 1.5 mm reference case. The dashed contour is the half-liquid interface. The [hero cutaway](figures/battery_melting_and_convection.png) uses the same reference simulation at 36 min.

## Transport mechanisms

![Transport mechanisms](figures/transport_mechanisms.png)

The convection-on/off comparison uses the 1.5 mm mesh at a nominal 5 s time step; the latent-heat control uses the 2 mm mesh at a nominal 5 s time step. Both use 2 W. The field sections are at 29 min with matched temperature scales. The displayed streamlines are in-plane projections of the exported velocity field.

## Materials and design

![Material comparison](figures/material_performance.png)

The alternative n-alkane inputs are approximate screening property sets. The doubled octadecane conductivity is hypothetical.

![Temperature and mass trade-offs](figures/thermal_design_tradeoffs.png)

Radial clearance comparisons use 2 W heating for one hour with unchanged axial clearances. The load envelope is a finite-duration screening calculation for the reference geometry; its 40 °C threshold is an assumed study criterion. Neither establishes a globally optimal or certified design.

## Verification

![Analytical verification and mesh sections](figures/analytical_verification.png)

The mesh images show longitudinal intersections of the actual three battery meshes. The Stefan front and temperature errors are measured against the one-phase similarity solution while axial spacing, time step and phase regularization are refined together. The conditional temperature GCI and failed experimental validation are discussed in the main README. No experimental validation claim is made.
