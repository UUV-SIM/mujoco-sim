"""Bounded body-frame force allocation for offline reference manoeuvres."""
from __future__ import annotations

import math

import numpy as np

LOOKAHEAD_M = 1.4


def hold(plant, point, speed=0., heading=0., *, cruise_speed=0., drift_s=0.):
    """Track a waypoint using simulated state feedback and physically mounted thrusters."""
    rot = plant.rotation
    commanded = np.asarray(point) - plant.position
    scout = plant.config.vehicle == "scout"
    c, s = math.cos(heading), math.sin(heading)
    velocity = speed * np.array((c, s, 0.))
    if scout:
        # The AUV controls surge and yaw, with no lateral thruster. Keep the
        # requested ground velocity in the course frame, and steer the hull
        # upstream using the known uniform current and cross-track error.
        normal = np.array((-s, c, 0.))
        cross = float(commanded @ normal)
        flow = float(plant.current @ normal)
        correction = math.atan2(cross - flow*drift_s, LOOKAHEAD_M)
        if cruise_speed > 0.:
            along = c*plant.current[0] + s*plant.current[1]
            # Turn into the flow on the approach. Retain that course during
            # braking, instead of demanding a 90-degree turn at zero speed.
            correction -= math.atan2(flow, max(.15, cruise_speed-along))
        heading += float(np.clip(correction, -.65, .65))
        c, s = math.cos(heading), math.sin(heading)
    error = rot.T @ commanded
    closing = rot.T @ (velocity - plant.velocity[:3])
    rel_speed = rot.T @ (velocity - plant.current)
    feed = -plant.drag(np.r_[rel_speed, np.zeros(3)])[:3]
    mass = plant.model.body_mass[plant.base]
    force = mass * (16. * error + 7. * closing) + feed
    target = np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))
    delta = rot.T @ target
    angles = (delta[2, 1] - delta[1, 2], delta[0, 2] - delta[2, 0],
              delta[1, 0] - delta[0, 1])
    gains = np.array((12., 12., 20.)) if scout else np.array((26., 40., 17.))
    damping = np.array((4., 6., 18.)) if scout else np.array((3.5, 5., 4.))
    moment = .5 * gains * angles - damping * plant.velocity[3:]
    plant.wrench(np.r_[force, moment])
