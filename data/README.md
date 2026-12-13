# Input data

## Meshes and material properties

`meshes/` contains seven unique original Gmsh meshes in metres, including the 2.0, 1.5 and 1.2 mm nominal annular resolutions and the alternate geometry/clearance meshes. Each named battery case in `cases/studies.yaml` points to its mesh. `src/geometry.py` can regenerate meshes if needed. Tag meanings are defined there.

The material values are stored in `cases/reference.yaml` and the overrides in `cases/studies.yaml`; there is no second material database. The battery conductivity and heat capacity are based on Drake et al. (2014), with a homogeneous effective density. Octadecane inputs use simplified constants informed by Faden et al. (2019), including phase-specific heat capacity and conductivity. The hexadecane and eicosane screening sets use transition and density data informed by Vélez et al. (2015), pure-component viscosity values from Queimada et al. (2003), and approximate phase-specific conductivity and heat-capacity values. These are not complete measured property curves and the values have not been fitted to the battery simulations. The aluminium enclosure surrogate is an assumed model material; the experimental cavity acrylic constants are specified in `verify.py`. Full citations are in the main README.

## Experimental measurements

`experimental_reference.npz` contains extracted numerical arrays from:

Faden, Moritz; Brüggemann, Dieter; König-Haagen, Andreas; Höhlein, Stephan; Linhardt, Christoph (2019), **Data for: Velocity field and phase boundary measurements during melting of n octadecane in a cubical test cell**, Mendeley Data, V1. [doi:10.17632/vwfy4csbcs.1](https://doi.org/10.17632/vwfy4csbcs.1).

The dataset is licensed [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The included NPZ is a format conversion and subset of the original data, not new measurements. Arrays use keys `e<repeat>_<minute>_<quantity>` for repeat experiments 2.1–2.4 at 60, 120, 180 and 240 min where available. Quantities are `pb_x`, `pb_y` (phase boundary positions), and `x`, `y`, `u`, `v` (PIV coordinates and velocity components). Positions are in mm and velocities in mm/s; absent measurements are not filled in. The comparison is implemented in `postprocess.py`. PIV statistics compare only finite, nonzero measured vectors on common liquid support, with coverage reported. Repeat experiments are separate observations, not independent pixels. The numerical comparison does not establish validation success.
