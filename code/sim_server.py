# ruff: noqa: E402
"""Isaac Sim server that flies the drones for the training environments."""

import argparse
import json
import pathlib
from multiprocessing.connection import Listener, wait

import numpy as np

from simulator import geometry
from simulator.reward import step_reward
from simulator.scenes import EpisodeSampler, load_scenes

PHYSICS_DT = 0.005
SUBSTEPS = 10
ARENA_SPACING = 40.0
ACTION_SCALE = (1.5, 1.5, 0.5)
HIDDEN = np.array([0.0, 0.0, -50.0])
RESOLUTION = (80, 48)
APERTURE = 20.955
OUTCOMES = ("goal", "collision", "altitude", "timeout")

parser = argparse.ArgumentParser(
    description=__doc__,
    allow_abbrev=False,
    formatter_class=argparse.ArgumentDefaultsHelpFormatter)
add = parser.add_argument
add("--scenes", default="scenes/train.jsonl", metavar="FILE", help="scene file")
add("--seed", type=int, default=0, help="random seed")
add("--num-envs", type=int, default=16, metavar="N", help="number of drones")
add("--port", type=int, default=6100, help="port on this machine")
add("--random-yaw", type=float, default=1.0, metavar="P",
    help="fraction of episodes with a random take-off yaw")
add("--episode-log", metavar="FILE",
    help="file that gets one JSON line per finished episode")
args = parser.parse_args()
scenes = load_scenes(args.scenes)

import omni_drones
from omegaconf import OmegaConf

config = OmegaConf.load(pathlib.Path(omni_drones.__file__).parents[1] / "examples" / "demo.yaml")
config.headless = True
config.sim.dt = PHYSICS_DT
app = omni_drones.init_simulation_app(config)

import carb
import omni.isaac.core.utils.prims as prim_utils
import omni_drones.utils.scene as scene_utils
import torch
from omni.isaac.core.objects import VisualCuboid
from omni.isaac.core.simulation_context import SimulationContext
from omni_drones.robots.drone import MultirotorBase
from omni_drones.sensors.camera import Camera, PinholeCameraCfg


class Simulator:
    """One stage with an arena, a drone and a depth camera per slot."""

    def __init__(self, num_envs, num_boxes):
        # synchronous rendering, so that the depth images show the current physics state
        settings = carb.settings.get_settings()
        for key in ("/app/asyncRendering", "/app/asyncRenderingLowLatency",
                    "/omni/replicator/asyncRendering"):
            settings.set(key, False)
        for key in ("/app/renderer/waitIdle", "/app/hydraEngine/waitIdle"):
            settings.set(key, True)

        self.context = SimulationContext(
            stage_units_in_meters=1.0, physics_dt=PHYSICS_DT, rendering_dt=PHYSICS_DT * SUBSTEPS,
            sim_params=config.sim, backend="torch", device=config.sim.device)
        self.device = self.context.device
        columns = int(np.ceil(np.sqrt(num_envs)))
        self.origins = np.array([
            [ARENA_SPACING * (i % columns), ARENA_SPACING * (i // columns)]
            for i in range(num_envs)])

        self.drone, self.controller = MultirotorBase.make(
            config.drone_model.name, config.drone_model.controller, self.device)
        self.drone.spawn(translations=[(*origin, 1.5) for origin in self.origins])
        self._build_arenas(num_boxes)
        drone_paths = [f"/World/envs/env_0/{self.drone.name}_{i}" for i in range(num_envs)]
        camera_paths = [f"{path}/base_link/DepthCam" for path in drone_paths]
        self._mount_cameras(camera_paths)

        self.context.reset()
        self.drone.initialize()
        camera_pattern = f"/World/envs/env_0/{self.drone.name}_.*/base_link/DepthCam"
        self.camera.initialize(camera_pattern)
        for walls, origin in zip(self.walls, self.origins):
            for wall, box in zip(walls, geometry.wall_boxes()):
                place_box(wall, box, origin)

        # the physics and camera views order the drones differently from the slots
        found = list(self.drone._view.prim_paths)
        self.drone_order = [found.index(path) for path in drone_paths]
        found = prim_utils.find_matching_prim_paths(camera_pattern)
        self.camera_order = [found.index(path) for path in camera_paths]
        self.nominal_drag = abs(float(self.drone.params["drag_coef"]))

    def _build_arenas(self, num_boxes):
        scene_utils.design_scene()
        prim_utils.create_prim(
            "/World/Light/Dome", "DomeLight", attributes={"inputs:intensity": 600.0})
        for i, origin in enumerate(self.origins):
            VisualCuboid(
                prim_path=f"/World/floors/env_{i}", position=np.array([*origin, -0.05]),
                scale=np.array([ARENA_SPACING, ARENA_SPACING, 0.1]), size=1.0)
        self.obstacles = [
            [VisualCuboid(prim_path=f"/World/obstacles/env_{i}/b_{j}", position=HIDDEN, size=1.0)
             for j in range(num_boxes)]
            for i in range(len(self.origins))]
        self.walls = [
            [VisualCuboid(prim_path=f"/World/walls/env_{i}/w_{j}", position=HIDDEN, size=1.0)
             for j in range(len(geometry.wall_boxes()))]
            for i in range(len(self.origins))]

    def _mount_cameras(self, paths):
        self.camera = Camera(PinholeCameraCfg(
            sensor_tick=0, resolution=RESOLUTION, data_types=["distance_to_image_plane"],
            usd_params=PinholeCameraCfg.UsdCameraCfg(
                focal_length=APERTURE / (2 * np.tan(geometry.HFOV / 2)),
                horizontal_aperture=APERTURE, clipping_range=(0.3, 1000.0))))
        mount = np.tile([0.15, 0.0, 0.0], (len(paths), 1))
        self.camera.spawn(paths, translations=mount, targets=mount + [1.0, 0.0, 0.0])
        width, height = RESOLUTION
        for path in paths:
            prim = prim_utils.get_prim_at_path(path)
            prim.GetAttribute("verticalAperture").Set(APERTURE * height / width)

    def teleport(self, slots, episodes):
        """Put the drones of these slots at rest at their take-off poses."""
        position, rotation = (pose.clone() for pose in self.drone.get_world_poses())
        velocity = self.drone.get_velocities().clone()
        for i, episode in zip(slots, episodes):
            k = self.drone_order[i]
            start = [*(episode.scene.start + self.origins[i]), episode.height]
            position[0, k] = torch.tensor(start, device=self.device, dtype=position.dtype)
            rotation[0, k] = torch.tensor(
                geometry.yaw_quaternion(episode.yaw), device=self.device, dtype=rotation.dtype)
            velocity[0, k] = 0
        self.drone.set_world_poses(position, rotation)
        self.drone.set_velocities(velocity)

    def set_dynamics(self, slots, episodes):
        """Give the drones of these slots the dynamics of their episodes."""
        def values(name):
            rows = np.stack([episode.dynamics[name] for episode in episodes])
            return torch.as_tensor(rows, dtype=torch.float32, device=self.device)

        drone = self.drone
        k = torch.as_tensor([self.drone_order[i] for i in slots], device=self.device)
        env = torch.zeros(1, dtype=torch.long, device=self.device)
        drone.masses[0, k] = drone.MASS_0[k] * values("mass")
        drone.gravity[0, k] = drone.masses[0, k] * 9.81
        drone.base_link.set_masses(drone.masses, env_indices=env)
        drone.inertias[0, k] = drone.INERTIA_0[k] * values("inertia")
        drone.base_link.set_inertias(
            torch.diag_embed(drone.inertias).flatten(-2), env_indices=env)
        thrust_to_weight = drone.THRUST2WEIGHT_0[k] * values("thrust_to_weight")
        drone.KF[0, k] = thrust_to_weight * drone.masses[0, k] * 9.81
        force_to_moment = drone.FORCE2MOMENT_0[k] * values("force_to_moment")
        drone.KM[0, k] = drone.KF[0, k] / force_to_moment
        # OmniDrones adds drag_coef * mass * velocity to the forces, so drag is negative
        drone.drag_coef[0, k] = -self.nominal_drag * values("drag")
        drone.tau_up[0, k] = values("tau_up")
        drone.tau_down[0, k] = values("tau_down")
        drone.throttle[0, k] = drone.rotors.f_inv(
            drone.gravity[0, k] / drone.KF[0, k].sum(-1, keepdim=True))

    def fly(self, actions):
        """Hold the actions for one control step, then render."""
        command = torch.zeros((len(actions), 5), device=self.device)
        command[self.drone_order] = torch.as_tensor(actions, device=self.device)
        vx, vy, vz = (command[:, :3] * torch.tensor(ACTION_SCALE, device=self.device)).unbind(-1)
        target_yaw = torch.atan2(command[:, 4], command[:, 3])[None, :, None]
        for _ in range(SUBSTEPS):
            state = self.drone.get_state()[..., :13]
            w, x, y, z = state[0, :, 3:7].unbind(-1)
            yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y ** 2 + z ** 2))
            c, s = torch.cos(yaw), torch.sin(yaw)
            target_vel = torch.stack([c * vx - s * vy, s * vx + c * vy, vz], -1)[None]
            self.drone.apply_action(
                self.controller.compute(state, target_vel=target_vel, target_yaw=target_yaw))
            self.context.step(render=False)
        for _ in range(2):  # the camera returns the previous render
            self.context.render()

    def read(self):
        """Depth images, positions, quaternions and velocities, in slot order."""
        depth = self.camera.get_images()["distance_to_image_plane"][:, 0].cpu().numpy()
        state = self.drone.get_state()[0, :, :13][self.drone_order]
        velocity = self.drone.get_velocities()[0][self.drone_order]
        state, velocity = (x.cpu().numpy().astype(np.float64) for x in (state, velocity))
        state[:, :2] -= self.origins
        return depth[self.camera_order], state[:, :3], state[:, 3:7], velocity


class Slot:
    """The current episode of one drone."""

    def __init__(self, sampler, prims, origin, log):
        self.sampler = sampler
        self.prims = prims
        self.origin = origin
        self.log = log
        self.shown = len(prims)
        self.done = True

    def start(self):
        """Begin a new episode and place its obstacles."""
        self.episode = self.sampler.sample()
        boxes = self.episode.scene.boxes
        for j, prim in enumerate(self.prims[:max(len(boxes), self.shown)]):
            if j < len(boxes):
                place_box(prim, boxes[j], self.origin)
            else:
                prim.set_world_pose(HIDDEN, geometry.yaw_quaternion(0.0))
        self.shown = len(boxes)
        self.boxes = np.concatenate([boxes, geometry.wall_boxes()])
        self.distance = 0.0
        self.steps = 0
        return self.episode

    def observe(self, depth, position, quaternion, velocity):
        """Score the last control step and return the observation."""
        scene, goal_height = self.episode.scene, self.episode.goal_height
        reward, reward_rest, outcome, self.distance = step_reward(
            position, scene.goal, goal_height, self.distance, self.boxes)
        is_first = self.steps == 0
        if is_first:
            reward, reward_rest, outcome = 0.0, 0.0, None
        self.steps += 1
        self.done = outcome is not None or self.steps >= scene.max_steps
        ending = (outcome or "timeout") if self.done else None
        if self.done and self.log:
            self.log.write(json.dumps({
                "scene": self.episode.index, "family": scene.family, "outcome": ending,
                "steps": self.steps}) + "\n")
            self.log.flush()
        return {
            "depth": geometry.encode_depth(depth),
            "state": geometry.state_vector(
                position, quaternion, velocity[:3], velocity[3:], scene.goal, goal_height),
            "reward": np.float32(reward),
            "reward_rest": np.float32(reward_rest),
            "is_first": is_first,
            "is_last": self.done,
            "is_terminal": outcome is not None,
            **{f"log/{name}": np.float32(ending == name) for name in OUTCOMES},
            "position": position.astype(np.float32),
            "yaw": np.float32(geometry.yaw_of(quaternion)),
            "goal": scene.goal.astype(np.float32),
            "quaternion": quaternion.astype(np.float32),
        }


def place_box(prim, box, origin):
    """Move a unit cube onto an obstacle box."""
    x, y, half_x, half_y, yaw = box
    height = geometry.OBSTACLE_HEIGHT
    position = np.array([x + origin[0], y + origin[1], height / 2])
    prim.set_world_pose(position, geometry.yaw_quaternion(yaw))
    prim.set_local_scale(np.array([2 * half_x, 2 * half_y, height]))


def serve(simulator, slots):
    """Answer the environments in lock-step until one of them disconnects."""
    listener = Listener(("127.0.0.1", args.port), backlog=128, authkey=b"scandreamer")
    print("Simulator ready", flush=True)
    clients = {}
    while len(clients) < len(slots):
        client = listener.accept()
        clients[client] = client.recv()
    requests = {}
    while True:
        for client in wait(list(clients)):
            try:
                requests[clients[client]] = client.recv()
            except (EOFError, ConnectionResetError):
                return
        if len(requests) < len(slots):
            continue
        actions = np.zeros((len(slots), 5), np.float32)
        new = []
        for i, slot in enumerate(slots):
            if requests[i][0] == "reset" or slot.done:
                new.append(i)
            else:
                actions[i] = requests[i][1]
        if new:
            episodes = [slots[i].start() for i in new]
            simulator.teleport(new, episodes)
            simulator.set_dynamics(new, episodes)
            for i, episode in zip(new, episodes):
                actions[i] = [0, 0, 0, np.cos(episode.yaw), np.sin(episode.yaw)]
        simulator.fly(actions)
        observations = [slot.observe(*data) for slot, *data in zip(slots, *simulator.read())]
        for client, i in clients.items():
            client.send(observations[i])
        requests.clear()


def main():
    """Build the stage and serve until training ends."""
    torch.manual_seed(args.seed)
    log, finished = None, 0
    if args.episode_log:
        log = open(args.episode_log, "a+", encoding="utf-8")
        log.seek(0)
        finished = sum(1 for _ in log)
    simulator = Simulator(args.num_envs, max(len(scene.boxes) for scene in scenes))
    slots = []
    for i in range(args.num_envs):
        sampler = EpisodeSampler(scenes, args.seed, i, finished, args.random_yaw)
        slots.append(Slot(sampler, simulator.obstacles[i], simulator.origins[i], log))
    serve(simulator, slots)
    app.close()


if __name__ == "__main__":
    main()
