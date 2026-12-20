# Vehicle and manipulator assembly review

This review is limited to the local composed scene. It does not establish measured mass properties or validate real hardware. The stock calibrated simulation remains a separate reference.

## Reference and geometry

The [Blue Robotics assembly guide](https://bluerobotics.com/learn/bluerov2-assembly/) specifies six thrusters for Standard and four external vertical thrusters for Heavy. The [Heavy retrofit instructions](https://bluerobotics.com/learn/bluerov2-heavy-configuration-retrofit-kit-installation/) show the Heavy guards and fairings. The Heavy visual assembly was corrected to put guards horizontally and align fairings, foam and thruster housings with that arrangement. Geometry is a visual reconstruction and its mount dimensions and resulting interference have not been independently measured. The site positions and physical inertias were not changed with the visual correction.

The Newton gripper has a simplified physical model and uses detailed visual geometry when the vendor assets are installed. The four-axis arm is a generic model with assumed dimensions and inertias. Scout is a generic exploratory vehicle and its mass and inertia are engineering assumptions. These must not be interpreted as measurements of commercial hardware. Neither the four-axis arm joint ranges nor the Scout hydrodynamic coefficients have independent validation.

## Checks and limitations

The local CPU tests `tests/test_subsea_heavy.py`, `tests/test_subsea_heavy_cad.py`, `tests/test_subsea_arm.py`, and `tests/test_subsea_mechanics.py` passed 26 cases. These include jaw motion, a contact fixture and basic arm reaction and buoyancy calculations. They do not establish full-vehicle collision clearance through the complete workspace, measured contact forces, real-time performance, or physical accuracy. Visual mesh placement and collider agreement need further inspection for each supported setup. The default Newton backend's articulated conversion remains an integration blocker until its additional constraints and contact forces are verified.

The revised Scout splits the hull collision proxy around the central vertical thruster and uses open visual ducts aligned to each motor axis. It retains the assumed 52 kg inertial properties. A CPU compilation and 100 steps completed with zero initial contacts. This bore is an engineering approximation, not a manufacturer drawing or a fluid-flow validation. Legacy assembly retains its previous topology.
