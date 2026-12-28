# R147 replay against recorded motion

On 20 December 2026 we compared UUV-SIM R147 on CPU and CUDA with Stonefish 1.5. The [mixed-pressure model](https://github.com/UUV-SIM/mujoco-sim/blob/a425b5e7c0ff4fe8246bd2c13a4b185a1fda5309/uuv_mujoco/config/r147/model.json) (`bluerov2_r147`, `mix01` / `pairmix01`) was fixed on 19 December before the transfer checks. The experiment evaluates open-loop motion under the fixed DFKI load. It does not measure simulator speed.

## Live Standard and DFKI replay

All five R147 v5 profiles use the same temporary panel law until the next CFD study. The model manifest (`uuv_mujoco/config/r147/model.json`) pins the original facet geometry, added inertia and archived 26-direction Iteration-CFD pressure table. The active solver does not load the table.

In body FLU axes, let `u` be the water-relative velocity at the dry center of mass and `r` the offset to a facet with outward unit normal `n`. The solver computes `v = u + omega cross r`, `s = dot(n, v)` and `t = v - s n`. Pressure uses `Cd max(s, 0)^2 n` with Cd = 1.0. Shear uses `Cf |t| t` with Cf = 0.026957039455246874 on every material. The solver multiplies their sum by minus half the water density times facet area, with a unit surface multiplier. The `pressure` diagnostic sums these forces and their moments about the center of mass. There is no separate translation or spin pressure. Live scales this sum once by the submerged volume fraction. The disk correction still depends on advance speed. All profiles omit direct wake interception.

The effective Cf was fitted on four low-thrust windows under the directional pressure law. All five profiles reuse it with Cd = 1.0. The fit does not identify a material property or establish accuracy outside those windows.

The rotational damping fit used the previous Cf of 0.00218 in a separate step. `bluerov2_r147` and `bluerov2_r147_live` retain linear rotational damping coefficients of 0.04424002246972033, 0.0 and 1.123624238904075 N m s/rad for roll, pitch and yaw, respectively. The moment and neutral variants keep their historical damping. The bare pool profile keeps zero linear rotational damping. The historical figures below describe the original model. The revised coefficients have not been validated against the recordings here.

Replay metrics identify the model manifest by SHA-256 and list the diagnostic columns in order. They are `pressure`, `circulation`, `damping`, `active`, `wet`, `inertia` and `world`. The comparison tool requires this identity and layout. Native archive comparisons still read the original active thrust, wet correction, added inertia and world wrench columns.

The live profile `bluerov2_r147_live` uses the revised law with an unladen Standard in water at 1,000 kg/m³. It assumes neutral buoyancy and a 20 mm restoring arm. Behavior near the waterline is approximate. The figures use the fully immersed DFKI configuration with its own loading. They do not validate the live profile.

To run the fully immersed profile in a finite Standard survey, use `make sim ARGS="--headless --profile bluerov2_r147"` on CPU or add `DEVICE=cuda GRAPH=1`. The survey has its own controller and initial conditions. Reproducing the figures requires the historical implementation, original DFKI releases and input histories.

The Stonefish 1.5 reference uses the 42-part R139 model with added mass, calibrated on the random and circle recordings. The replay matches inputs and scoring across models. It does not compare equal calibration budgets.

## Inputs and scoring

The figures use processed [DFKI BlueROV2 v3 recordings](https://zenodo.org/records/17360027) by J. Khanmeh, B. Wehbe, E. Simetti and G. Indiveri (2025), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The twelve releases came from one previously studied serpentine run. The [comparison code](https://github.com/UUV-SIM/mujoco-sim/blob/a425b5e7c0ff4fe8246bd2c13a4b185a1fda5309/tools/r147_compare.py) matches each release and its six nominal thruster force histories, reconstructed from measured motor outputs and voltage at 80 Hz. After release, each solver advanced 60,000 steps of 0.5 ms without measured state corrections.

The [scoring code](https://github.com/UUV-SIM/mujoco-sim/blob/a425b5e7c0ff4fe8246bd2c13a4b185a1fda5309/tools/r147_scores.py) samples motion at 10 Hz starting 0.1 s after release. It averages squared errors within each start, averages those results equally across starts, then takes the square root. Surge and sway are forward and lateral velocities scored only at shared valid samples. Depth is relative to release. Roll and pitch differences wrap to ±180°. Accumulated yaw retains full turns.

The [bar chart](../assets/readme/real2sim.svg) uses the full 30 s results. The [curves](../assets/readme/dfki-replay.svg) repeat the calculation from release through each elapsed time for relative depth and accumulated yaw. Both include all twelve starts, including fully immersed trajectories that continued outside the tank bounds. R147 stayed inside throughout 8 of 12 starts on each device and Stonefish on 7 of 12.

## Root mean square errors

Lower values indicate closer agreement with the recording. The boundary check stops each start before the first crossing by any of the three models, leaving 2,846 shared time points. The sensitivity check removes `r220` from all three models while retaining it in the main result.

| Window         | Model         | Surge (m/s) | Sway (m/s) | Depth (cm) | Roll (°) | Pitch (°) | Yaw (°) |
| -------------- | ------------- | ----------: | ---------: | ---------: | -------: | --------: | ------: |
| Full 30 s      | R147 CPU      |      0.0587 |     0.0525 |      67.90 |    13.08 |      7.97 |   74.36 |
| Full 30 s      | R147 CUDA     |      0.0587 |     0.0525 |      67.90 |    13.08 |      7.97 |   74.36 |
| Full 30 s      | Stonefish 1.5 |      0.0674 |     0.0581 |      86.66 |    12.60 |     12.18 |   97.12 |
| First 5 s      | R147 CPU      |      0.0410 |     0.0478 |      13.48 |    12.74 |      6.67 |   11.42 |
| First 5 s      | R147 CUDA     |      0.0410 |     0.0478 |      13.48 |    12.74 |      6.67 |   11.42 |
| First 5 s      | Stonefish 1.5 |      0.0453 |     0.0586 |       9.95 |    12.42 |      9.26 |    9.39 |
| In tank        | R147 CPU      |      0.0489 |     0.0492 |      39.46 |    11.30 |      7.52 |   25.74 |
| In tank        | R147 CUDA     |      0.0489 |     0.0492 |      39.46 |    11.30 |      7.52 |   25.74 |
| In tank        | Stonefish 1.5 |      0.0649 |     0.0529 |      51.06 |    10.69 |     10.42 |   36.40 |
| Without `r220` | R147 CPU      |      0.0497 |     0.0491 |      51.38 |    12.35 |      7.71 |   29.25 |
| Without `r220` | R147 CUDA     |      0.0497 |     0.0491 |      51.38 |    12.35 |      7.71 |   29.25 |
| Without `r220` | Stonefish 1.5 |      0.0673 |     0.0545 |      65.97 |    12.10 |     11.58 |   41.49 |

In the first 5 s, R147 had higher depth, roll and yaw errors. Over 30 s, only roll remained higher. Removing `r220` reduced the accumulated yaw error for both simulators and preserved that ordering.

## Transfer to withheld windows

A separate check used eleven 5 s windows from the random and circle recordings withheld during calibration. These windows do not contribute to the charts.

| Window       | Model         | Surge (m/s) | Sway (m/s) | Depth (cm) | Roll (°) | Pitch (°) | Yaw (°) |
| ------------ | ------------- | ----------: | ---------: | ---------: | -------: | --------: | ------: |
| Withheld 5 s | R147 CPU      |      0.0452 |     0.0591 |      14.59 |    14.45 |      8.56 |   18.78 |
| Withheld 5 s | R147 CUDA     |      0.0452 |     0.0591 |      14.59 |    14.45 |      8.56 |   18.78 |
| Withheld 5 s | Stonefish 1.5 |      0.0616 |     0.0537 |      11.36 |    13.84 |      9.38 |   15.25 |

R147 had lower surge and pitch errors but higher sway, relative depth, roll and accumulated yaw errors. The records had already been studied. These checks cannot establish performance on new dives or a general simulator ranking.
