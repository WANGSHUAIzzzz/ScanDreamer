"""Scene files and random training episodes."""

import json
from typing import NamedTuple

import numpy as np

# name: (low, high, values per drone); tau is absolute, the others scale the nominal value
DYNAMICS = {
    "mass": (0.90, 1.10, 1),
    "inertia": (0.85, 1.15, 3),
    "thrust_to_weight": (0.85, 1.15, 4),
    "force_to_moment": (0.85, 1.15, 4),
    "drag": (0.75, 1.25, 1),
    "tau_up": (0.37, 0.49, 4),
    "tau_down": (0.37, 0.49, 4),
}
DYNAMICS_STREAM = 0x4452
HEIGHT_RANGE = (1.0, 2.2)
MAX_CLIMB = 1.0


class Scene(NamedTuple):
    """One navigation task; boxes are rows of (cx, cy, hx, hy, yaw)."""

    family: str
    start: np.ndarray
    goal: np.ndarray
    start_yaw: float
    max_steps: int
    boxes: np.ndarray


class Episode(NamedTuple):
    """A scene with its take-off pose, goal height and drone dynamics."""

    index: int
    scene: Scene
    yaw: float
    height: float
    goal_height: float
    dynamics: dict


def load_scenes(path):
    """Read a JSON-lines scene file."""
    scenes = []
    with open(path, encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            scenes.append(Scene(
                family=record["family"],
                start=np.array(record["start"], np.float64),
                goal=np.array(record["goal"], np.float64),
                start_yaw=record["start_yaw"],
                max_steps=record["max_steps"],
                boxes=np.array(record["boxes"], np.float64).reshape(-1, 5),
            ))
    return scenes


class EpisodeSampler:
    """Random scenes, take-off poses and drone dynamics of one slot."""

    def __init__(self, scenes, seed, slot, offset, random_yaw):
        self.scenes = scenes
        self.random_yaw = random_yaw
        self.rng = np.random.default_rng([seed, slot, offset])
        self.dynamics_rng = np.random.default_rng([seed, slot, offset, DYNAMICS_STREAM])

    def sample(self):
        """Draw the next episode."""
        index = int(self.rng.integers(len(self.scenes)))
        scene = self.scenes[index]
        yaw = scene.start_yaw
        if self.rng.random() < self.random_yaw:
            yaw = self.rng.uniform(-np.pi, np.pi)
        while True:
            height, goal_height = self.rng.uniform(*HEIGHT_RANGE, 2)
            if abs(goal_height - height) <= MAX_CLIMB:
                break
        dynamics = {
            name: low + (high - low) * self.dynamics_rng.random(size)
            for name, (low, high, size) in DYNAMICS.items()
        }
        return Episode(index, scene, yaw, float(height), float(goal_height), dynamics)
