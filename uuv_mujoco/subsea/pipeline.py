"""Subsea spool, inspection anomalies and a passive, contact-driven valve."""
from xml.etree import ElementTree as ET

import numpy as np

from .vehicle import GOLD, RUBBER, STEEL, vec

PIPE = ".37 .45 .40 1"
OXIDE = ".60 .257 .107 1"
CERAMIC = ".77 .73 .59 1"
SCALE = .70
LEGACY_VALVE = (21., 0., -3.305)
VALVE = (LEGACY_VALVE[0]*SCALE, *LEGACY_VALVE[1:])
# Leave the original one-metre stopping clearance, rounded to a survey cell.
SURVEY_END = round((VALVE[0] - 1.) * 4) / 4
PIPE_Y = 1.5
PIPE_Z = -3.39


def block(parent, name, pos, half_sizes, color, **kwargs):
    return ET.SubElement(parent, "geom", name=name, type="box", pos=vec(*pos), size=vec(*half_sizes),
                         rgba=color, **kwargs)


def tube(parent, name, start, end, radius, color, **kwargs):
    return ET.SubElement(parent, "geom", name=name, type="cylinder", fromto=vec(*start, *end),
                         size=str(radius), rgba=color, **kwargs)


def _valve(world, resistance, valve):
    """Primitive contact replaces a concave mesh. No actuator can turn this shaft."""
    x, y, z = valve
    for k, side in enumerate((-1, 1)):
        block(world, f"skid_{k}", (x+.32, side*.28, -4.2), (.09, .055, .77), STEEL)
        block(world, f"footing_{k}", (x+.32, side*.28, -4.94), (.30, .155, .055), RUBBER)
    block(world, "skid_brace", (x+.32, y, z-.19), (.09, .34, .049), STEEL)
    tube(world, "valve_line", (x+.32, -.37, z), (x+.32, PIPE_Y, z), .098, PIPE)
    for i, yc in enumerate((-.305, -.162, .162, .65)):
        tube(world, f"flange_branch_{i}", (x+.32, yc-.025, z), (x+.32, yc+.025, z), .153, STEEL)
    tube(world, "valve_body", (x+.112, y, z), (x+.49, y, z), .149, GOLD)
    tube(world, "valve_bonnet", (x+.079, y, z), (x+.113, y, z), .104, RUBBER)
    for i in range(8):
        theta = np.pi*i/4
        yp, zp = .120*np.cos(theta), z+.120*np.sin(theta)
        tube(world, f"flange_bolt_valve_{i}", (x+.103, yp, zp), (x+.12, yp, zp), .012, STEEL)
    hub = ET.SubElement(world, "body", name="valve_rotor", pos=vec(*valve))
    ET.SubElement(hub, "joint", name="valve", type="hinge", axis="1 0 0",
                  range="0 1.5707963268", limited="true", armature=".003", damping=".038",
                  frictionloss=str(resistance), solreflimit=".005 1",
                  solreffriction=".004 1", solimpfriction=".999 .999 .0001")
    # The two fingers squeeze a 30 mm stem. A gripper free to slip cannot rotate a locked valve.
    block(hub, "valve_handle", (0, 0, 0), (.014, .015, .092), ".90 .22 .065 1",
          mass=".19", friction="1.4 .006 .0005", condim="4", solref=".005 1")
    tube(hub, "valve_spindle", (.014, 0, 0), (.078, 0, 0), .010, STEEL, mass=".033")
    for side in (-1, 1):
        block(hub, f"valve_tip_{side}", (0, 0, side*.092), (.015, .016, .009), CERAMIC,
              mass=".009")
    ET.SubElement(hub, "site", name="handle_axis", size=".001")


def add_pipeline(world, seed, resistance, *, version=2):
    """Slightly vary support layout and anomaly locations while preserving the test corridor."""
    rng = np.random.default_rng(seed)
    scale = SCALE if version == 2 else 1.
    valve = VALVE if version == 2 else LEGACY_VALVE
    y, z = PIPE_Y, PIPE_Z
    tube(world, "pipe_main", (-2.*scale, y, z), (valve[0]+.32, y, z), .163, PIPE)
    for i in range(11):
        x = (2*i+.18)*scale
        tube(world, f"flange_{i}", (x-.04, y, z), (x+.04, y, z), .194, STEEL)
        if i % 2 == 0:
            for j in range(8):
                a = np.pi*j/4
                yp, zp = y+.176*np.cos(a), z+.176*np.sin(a)
                tube(world, f"bolt_{i}_{j}", (x-.053, yp, zp), (x+.053, yp, zp), .010, RUBBER)
        if i not in (3, 6, 7):
            span = x + .23 + rng.uniform(-.09, .09)
            block(world, f"support_{i}", (span, y, -4.24), (.088, .12, .74), STEEL)
            block(world, f"foot_{i}", (span, y, -4.95), (.32, .39, .05), RUBBER)
            block(world, f"saddle_{i}", (span, y, z-.18), (.13, .22, .04), OXIDE)
    for i, x in enumerate((1.35, 7.54, 17.59)):
        block(world, f"anode_{i}", (x*scale, y, z+.173), (.13, .048, .025), CERAMIC)
    # The low side of the sand ridge leaves an exposed upper segment.
    for i, x in enumerate((5.32, 6.56)):
        ET.SubElement(world, "geom", type="ellipsoid", name=f"seabed_burial_{i}",
                      pos=vec(x*scale, y+.44, -5.), size=f"{1.9*scale:g} .99 1.87", rgba=".53 .47 .335 1")
    tee = 9.43*scale
    tube(world, "pipe_tee", (tee, y, z), (tee, 3.7, z), .13, PIPE)
    for i in range(9):
        a, b = i*np.pi/18, (i+1)*np.pi/18
        def point(t):
            return tee+.50-.50*np.cos(t), 3.7+.50*np.sin(t), z
        tube(world, f"pipe_elbow_{i}", point(a), point(b), .13, PIPE)
    tube(world, "pipe_return", (tee+.50, 4.2, z), (24.*scale, 4.2, z), .13, PIPE)
    # Visible protrusions simulate separated coating and an encrusted repair.
    # Labels remain in the scorer. The detector reads only polar measurements and navigation.
    for i, anchor in enumerate((4.21, 12.83, 18.98)):
        x = (anchor + rng.uniform(-.26, .26))*scale
        block(world, f"defect_{i}", (x, y-.25, z+.036), (.12, .135, .093), OXIDE,
              euler=vec(.08, .06, .04*i))
        for j in range(3):
            ET.SubElement(world, "geom", type="ellipsoid", name=f"defect_scale_{i}_{j}",
                          pos=vec(x-.08+j*.08, y-.378, z+.05), size=".045 .031 .068", rgba=OXIDE)
    _valve(world, resistance, valve)
    ET.SubElement(world, "site", name="mission_goal", pos=f"{SURVEY_END:g} 0 -3.2" if version == 2 else "20 0 -3.2", size=".001")


def add_lift(world, reach, y, z):
    """A loose steel-colored, slightly negatively buoyant block on a pedestal."""
    half_height = (z-.080 + 5.)/2
    block(world, "lift_stand", (reach, y, -5.+half_height), (.09, .09, half_height), RUBBER)
    bar = ET.SubElement(world, "body", name="test_bar", pos=vec(reach, y, z))
    ET.SubElement(bar, "freejoint", name="test_bar_free")
    block(bar, "test_bar_grip", (0, 0, 0), (.014, .015, .080), GOLD, mass=".218",
          friction="1.5 .005 .0005", solref=".005 1", condim="4")
