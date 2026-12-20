"""Polar observations, causal delivery and an inspection-specific line follower."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .pipeline import SURVEY_END
from .echo import EchoConfig, EchoFrame, Imager


@dataclass(frozen=True)
class Ping:
    frame: EchoFrame
    origin: np.ndarray
    heading: float
    lateral: float
    along: float = 0.
    basis_xy: np.ndarray | None = None

    def project_xy(self, ranges, bearings):
        """Project centre rays using the sensor attitude at capture time."""
        axes = self.basis_xy
        if axes is None:
            c, s = math.cos(self.heading), math.sin(self.heading)
            axes = np.array([[c, -s], [s, c]])
        # Bearing increases towards starboard. Elevation is unresolved.
        rays = np.column_stack((ranges*np.cos(bearings), -ranges*np.sin(bearings)))
        return rays @ axes.T + self.origin[:2]


class EchoClock:
    """Capture on the simulation clock. Keep the sample private until its return time."""

    def __init__(self, model, profile: EchoConfig, epoch=0, *, surface_at=None, min_delay_s=0.):
        self.surface_at, self.min_delay_s = surface_at, min_delay_s
        if profile.hz > 1/model.opt.timestep or 2*profile.range_m*profile.hz/profile.sound_speed_m_s > 1:
            raise ValueError("Sonar rate exceeds the physics or two-way propagation limit")
        self.sensor = Imager(model, profile)
        self.epoch = epoch
        self.next_sequence = 0
        self.pending = deque()
        self.latest = self.delivery_s = None
        self.delivered = 0
        self.last_time = -1.

    @property
    def due(self):
        return self.next_sequence / self.sensor.config.hz

    def update(self, data, *, capture=True):
        now = float(data.time)
        if now < self.last_time:
            raise ValueError("Create a new sensor epoch on reset")
        self.last_time = now
        if capture and now + 1e-9 >= self.due:
            if now + 1e-9 >= self.due + 1/self.sensor.config.hz:
                raise ValueError("Missed a scheduled imager capture")
            sid = self.sensor.site_id
            surface = self.surface_at(self.sensor.config.site) if self.surface_at else None
            water = {} if surface is None else {"surface_z": surface}
            frame = self.sensor.capture(data, self.next_sequence, self.epoch, **water)
            rotation = data.site_xmat[sid].reshape(3, 3)
            self.pending.append(Ping(frame, data.site_xpos[sid].copy(),
                                     math.atan2(rotation[1, 0], rotation[0, 0]),
                                     float(data.joint("world_joint").qpos[1]),
                                     float(data.joint("world_joint").qpos[0]),
                                     rotation[:2, :2].copy()))
            self.next_sequence += 1
        released = []
        while self.pending:
            frame = self.pending[0].frame
            if max(frame.arrival_s, frame.capture_s + self.min_delay_s) > now + 1e-10:
                break
            self.latest = self.pending.popleft()
            self.delivery_s = now
            self.delivered += 1
            released.append(self.latest)
        return released


class Survey:
    """Trace a port-side linear structure and cluster persistent protrusions.

    Only a polar image and navigation pose enter the tracker. Survey thresholds
    are engineering priors for this task, not a general fault classifier.
    """

    def __init__(self, world):
        self.world = world
        self.occupied = set()
        self.errors = []
        self.line = None
        self.last_seen = -np.inf
        self.lateral_target = 0.
        self.votes = []
        self.frames = 0
        self.cells = set()
        self._seen = set()
        self.bins = {"pool": 4, "pipeline": int(SURVEY_END*4)}.get(world, 80)

    @property
    def coverage(self):
        """Fraction of visible structure or surveyed track in 25 cm intervals."""
        return len(self.occupied) / self.bins

    def _transect(self, ping):
        """Count distinct XY return cells supported by two separate observations."""
        frame = ping.frame
        # Reject near self-echoes. Use strongest returns and projected slant
        # ranges, with no object IDs, terrain labels or depth information.
        usable = frame.ranges_m >= .9
        if not usable.any():
            return
        image = frame.intensity[usable]
        strongest = image.argmax(axis=0)
        mask = image[strongest, np.arange(len(strongest))] > .0002
        # A route bin needs a real return. An in-water but blank frame or
        # an isolated noise spike must not certify the sensor along a route.
        if not np.any(mask[1:] & mask[:-1]):
            return
        if 0 <= ping.along < self.bins * .25:
            self.occupied.add(int(ping.along * 4))
        r = frame.ranges_m[usable][strongest[mask]]
        xy = ping.project_xy(r, frame.bearings_rad[mask])
        cells = set(map(tuple, np.floor(xy * 4).astype(int).tolist()))
        self.cells.update(self._seen & cells)
        self._seen.update(cells)

    def accept(self, ping: Ping):
        f = ping.frame
        self.frames += 1
        if not f.valid:
            return
        if self.world not in ("pipeline", "farm"):
            self._transect(ping)
            return
        # Dominant, finite-range returns per bearing. Positive sonar angles
        # point to starboard while navigation uses the opposite yaw convention.
        bearing = f.bearings_rad
        strongest = f.intensity.argmax(axis=0)
        values = f.intensity[strongest, np.arange(len(bearing))]
        mask = (bearing < -.20) & (values > .0004)
        ranges = f.ranges_m[strongest[mask]]
        x, y = ping.project_xy(ranges, bearing[mask]).T
        keep = (x >= 0.) & (x < self.bins*.25) & (y > .75) & (y < 2.35)
        if np.count_nonzero(keep) < 6:
            return
        x, y = x[keep], y[keep]
        line = float(np.median(y))
        allowed = np.abs(y-line) < .17
        if np.mean(allowed) < .45:
            return
        self.line = line - ping.lateral
        self.last_seen = f.capture_s
        # Follow the fitted structure with a nominal clearance to its visible surface.
        reference = 1.37 if self.world == "pipeline" else 1.475
        self.lateral_target = .85*self.lateral_target + .15*float(np.clip(line-reference, -.22, .22))
        self.errors.append(abs(self.line-reference))
        if 1.0 <= self.line <= 2.0:
            self.occupied.update(np.floor(x[allowed] / .25).astype(int).tolist())
        if self.world == "pipeline":
            # At grazing incidence a narrow beam can cover a long stretch
            # of pipe. Project its angular width onto the local parallel line
            # (dx/dtheta = det(basis) * range^2 / lateral separation).
            # Only resolve protrusions within one 25 cm survey interval.
            area = abs(float(np.linalg.det(ping.basis_xy))) if ping.basis_xy is not None else 1.
            aperture = max(f.config.azimuth_width_deg, f.config.fov_deg / max(1, f.config.beams-1))
            width = math.radians(aperture) * area * ranges[keep]**2
            resolved = width <= .25 * np.abs(y - ping.origin[1])
            candidates = x[resolved & (y < line-.17) & (y > line-.45)]
            if len(candidates) >= 3:
                for cluster in np.split(np.sort(candidates), np.flatnonzero(np.diff(np.sort(candidates)) > .28)+1):
                    if len(cluster) >= 3 and np.ptp(cluster) <= .6:
                        self.votes.append((f.sequence, float(np.median(cluster)), float(ping.origin[0])))

    def detections(self):
        # A burst of correlated frames can repeat a shadow or a grazing return.
        # Require viewpoints separated by at least one cluster width.
        width = .55
        groups = []
        for vote in sorted(self.votes, key=lambda v: v[1]):
            if not groups or vote[1] - groups[-1][0][1] > width:
                groups.append([])
            groups[-1].append(vote)
        detections = []
        for group in groups:
            sequences, positions, origins = zip(*group)
            if len(set(sequences)) >= 4 and max(origins) - min(origins) >= width:
                detections.append(round(float(np.median(positions)), 3))
        return detections

    def observation(self, now):
        return {"coverage": self.coverage, "targets": self.detections(),
                    "standoff": self.line if now - self.last_seen < .5 else None,
                    "cells": len(self.cells)}

    def score(self, truth):
        # Hidden scene annotations are consumed only here, after control.
        remaining = list(truth)
        matched = 0
        detections = self.detections()
        for x in detections:
            if remaining:
                nearest = min(remaining, key=lambda q: abs(q-x))
                if abs(nearest-x) <= .35:
                    matched += 1
                    remaining.remove(nearest)
        return {"coverage": self.coverage, "median_standoff_error_m":
                float(np.median(self.errors)) if self.errors else None,
                "detections_m": detections, "expected_m": [float(x) for x in truth],
                "true_positive": matched, "false_positive": len(detections)-matched,
                "misses": len(remaining), "tracked_frames": len(self.errors)}
