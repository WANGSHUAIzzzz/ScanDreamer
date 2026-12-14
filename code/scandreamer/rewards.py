"""Training rewards computed from the scan map: geodesic progress and the forward cone."""

import math

import numpy as np

from scandreamer.scan_map import COST_BLOCKED
from simulator.reward import GOAL_RADIUS

COST_MAX = 60.0
CAP_SLACK = 0.05
TIME_STEP = 0.05
FADE_START, FADE_WIDTH = 1.25, 0.5

f32 = np.float32


def _potential(cost, altitude_error):
    cost = f32(cost)
    distance = np.sqrt(cost * cost + altitude_error * altitude_error)
    return max(distance - f32(GOAL_RADIUS), f32(0.0))


class GeodesicProgress:
    """Reward for the decrease of the cost-to-go, capped by the distance flown."""

    def __init__(self, weight, cap, potential_3d):
        self.weight, self.cap, self.potential_3d = weight, cap, potential_3d

    def reset(self, cost, xy, altitude_error, goal_distance):
        """Start an episode at its first observation."""
        self.reachable = cost < COST_BLOCKED
        self.cost = min(float(cost if self.reachable else goal_distance), COST_MAX)
        self.xy = xy
        self.altitude_error = f32(altitude_error)
        self.potential = _potential(self.cost, self.altitude_error)

    def step(self, cost, xy, altitude_error, arrived):
        """Reward of one control step."""
        moved = float(np.hypot(*(xy - self.xy)))
        previous = self.cost
        if cost < COST_BLOCKED:
            self.cost = min(float(cost), COST_MAX)
        elif not self.reachable:
            self.cost = previous + moved  # no route known: the cost grows with the distance flown
        self.reachable = cost < COST_BLOCKED
        self.xy = xy
        if self.potential_3d:
            return self._step_3d(moved, f32(altitude_error), arrived)
        return self.weight * min(previous - self.cost, self.cap * moved + CAP_SLACK)

    def _step_3d(self, moved, altitude_error, arrived):
        potential = _potential(self.cost, altitude_error)
        drop = self.potential if arrived else self.potential - potential
        step = np.hypot(f32(moved), abs(altitude_error - self.altitude_error))
        self.potential, self.altitude_error = potential, altitude_error
        return f32(self.weight) * min(drop, f32(self.cap) * step + f32(CAP_SLACK))


def forward_cone_penalty(state, map_meta, weight, angle, min_speed):
    """Penalty for flying outside the camera's forward cone, faded out near the goal."""
    vx, vy = state[5], abs(state[6])
    speed = np.sqrt(vx * vx + vy * vy)
    c, s = f32(math.cos(math.radians(angle))), f32(math.sin(math.radians(angle)))
    outside, along = vy * c - vx * s, vx * c + vy * s  # distance to the cone's edge, and along it
    excess = f32(0.0)
    if outside > 0:
        excess = outside if along >= 0 else speed
    gate = np.clip((speed - f32(min_speed)) / f32(min_speed), f32(0.0), f32(1.0))
    dx, dy, dz = map_meta[8] - map_meta[4], map_meta[9] - map_meta[5], state[4]
    distance = np.sqrt(dx * dx + dy * dy + dz * dz)
    fade = np.clip((distance - f32(FADE_START)) / f32(FADE_WIDTH), f32(0.0), f32(1.0))
    return (f32(0.0) - f32(weight) * f32(TIME_STEP) * gate * excess) * fade
