"""Navigation environment: one drone of the simulator, its scan map and the geodesic reward."""

import functools
import time
from multiprocessing.connection import Client

import elements
import embodied
import numpy as np
from dreamerv3.main import wrap_env

from scandreamer.rewards import GeodesicProgress, forward_cone_penalty
from scandreamer.scan_map import GeodesicPlanner, ScanMap, map_observation
from simulator.geometry import DEPTH_MAX, DEPTH_MIN

AUTHKEY = b"scandreamer"


class NavigationEnv(embodied.Env):
    """One drone of the simulator as a DreamerV3 environment."""

    def __init__(self, slot, port, reward, use_map, arrival, potential_3d, cone_weight, cone_angle,
                 cone_min_speed, progress_weight, progress_cap):
        self.slot = slot
        self.port = port
        self.geodesic = reward == "geodesic"
        self.use_map = use_map
        self.arrival = arrival
        self.cone = (cone_weight, cone_angle, cone_min_speed)
        self.progress = GeodesicProgress(progress_weight, progress_cap, potential_3d)
        self.scan_map = ScanMap()
        self.planner = GeodesicPlanner()
        self.step_index = 0
        self.connection = None
        self.done = True

    @functools.cached_property
    def obs_space(self):
        spaces = {
            "depth": elements.Space(np.uint8, (48, 80, 1)),
            "state": elements.Space(np.float32, (15,)),
            "reward": elements.Space(np.float32),
            "is_first": elements.Space(bool),
            "is_last": elements.Space(bool),
            "is_terminal": elements.Space(bool),
            "log/goal": elements.Space(np.float32),
            "log/collision": elements.Space(np.float32),
            "log/altitude": elements.Space(np.float32),
            "log/timeout": elements.Space(np.float32),
        }
        if self.use_map:
            spaces["map_fine"] = elements.Space(np.uint8, (64, 64, 3))
            spaces["map_coarse"] = elements.Space(np.uint8, (56, 56, 2))
            spaces["cost_coarse"] = elements.Space(np.float32, (56, 56))
            spaces["cost_fine"] = elements.Space(np.float16, (48, 48))
            spaces["cost_fine_center"] = elements.Space(np.float32, (2,))
            spaces["map_meta"] = elements.Space(np.float32, (10,))
            spaces["reward_rest"] = elements.Space(np.float32)
        if self.arrival:
            spaces["arrived"] = elements.Space(bool)
        return spaces

    @property
    def act_space(self):
        return {
            "action": elements.Space(np.float32, (5,), -1.0, 1.0),
            "reset": elements.Space(bool),
        }

    def step(self, action):
        # connected here because make_agent builds an environment only for its spaces
        if self.connection is None:
            self.connection = self._connect()
        if action["reset"] or self.done:
            self.connection.send(("reset",))
        else:
            self.connection.send(("step", np.asarray(action["action"], np.float32)))
        obs = self.connection.recv()
        self.done = obs["is_last"]
        if self.geodesic:
            self._add_geodesic(obs)
        return {key: obs[key] for key in self.obs_space}

    def _connect(self):
        for _ in range(60):
            try:
                connection = Client(("127.0.0.1", self.port), authkey=AUTHKEY)
                connection.send(self.slot)
                return connection
            except (ConnectionRefusedError, ConnectionResetError, EOFError):
                time.sleep(1.0)
        raise ConnectionError(f"no simulator on port {self.port}")

    def _add_geodesic(self, obs):
        """Update the map and replace the Euclidean progress reward by the geodesic one."""
        first = obs["is_first"]
        position = np.asarray(obs["position"], np.float64)
        yaw = float(obs["yaw"])
        if first:
            self.step_index = 0
            self.scan_map.reset(position, yaw, np.asarray(obs["goal"], np.float64))
        scale = np.float32((DEPTH_MAX - DEPTH_MIN) / 255.0)
        depth = DEPTH_MIN + obs["depth"][..., 0].astype(np.float32) * scale
        self.scan_map.write(depth, position, np.asarray(obs["quaternion"], np.float64))
        self.planner.update(self.scan_map, self.step_index, force=first)
        if self.use_map:
            obs.update(map_observation(self.scan_map, self.planner, position, yaw))

        xy = position[:2]
        cost = self.planner.cost_at(self.scan_map.to_start(xy))
        if self.use_map:
            cost = float(np.float32(cost))  # single precision like the map observation
        altitude_error = obs["state"][4]
        arrived = bool(obs["log/goal"] > 0)
        progress = cone = 0.0
        if first:
            goal_distance = float(np.hypot(*self.scan_map.goal))
            self.progress.reset(cost, xy, altitude_error, goal_distance)
        else:
            progress = self.progress.step(cost, xy, altitude_error, arrived)
            if self.cone[0] > 0:
                cone = forward_cone_penalty(obs["state"], obs["map_meta"], *self.cone)
        obs["reward"] = np.float32(float(obs["reward_rest"]) + float(progress) + float(cone))
        obs["arrived"] = arrived
        self.step_index += 1


def make_env(config, slot, **options):
    """Navigation environment with DreamerV3's standard wrappers."""
    return wrap_env(NavigationEnv(slot, **options), config)
