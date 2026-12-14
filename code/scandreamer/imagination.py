"""Map-grounded imagination: pose prior, geodesic progress, wall contact and arrival."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from scandreamer.rewards import COST_MAX, FADE_START, FADE_WIDTH, TIME_STEP
from scandreamer.scan_map import COARSE, COST_BLOCKED, FINE, NODE
from simulator.reward import GOAL_RADIUS, GOAL_REWARD

f32 = jnp.float32
i32 = jnp.int32

SPEED_SCALE, CLIMB_SCALE = 1.5, 0.5  # commands of 1 in m/s
# first-order lags from command to motion, fitted on recorded flights
SPEED_RATE, SPEED_GAIN = 0.06186, 0.8779
YAW_RATE, YAW_GAIN = 0.05988, 1.62709
CLIMB_RATE, CLIMB_GAIN = 0.026, 0.92

COST_UNREACHABLE = 98.0
PROGRESS_SLACK = 0.02  # in m; the environment reward uses 0.05
NO_WALL = 9.0
EPSILON = 1e-6
WALL_WINDOW = np.mgrid[-4:5, -4:5].reshape(2, -1).T.astype(np.int32)
BOUND_STEPS = 64


def wrap_angle(angle):
    """Wrap an angle to [-pi, pi)."""
    return (angle + jnp.pi) % (2 * jnp.pi) - jnp.pi


def rotate(vector, angle):
    """Rotate planar vectors by an angle."""
    x, y = vector[..., 0], vector[..., 1]
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    return jnp.stack([cos * x - sin * y, sin * x + cos * y], -1)


def lookup_cost(fine, fine_center, coarse, coarse_center, xy):
    """Cost-to-go at points (N, M, 2): the fine patch where it reaches, else the coarse one."""
    fine_cost, inside = _interpolate_cost(fine, fine_center, NODE, xy)
    coarse_cost, _ = _interpolate_cost(coarse, coarse_center, COARSE, xy)
    return jnp.clip(jnp.where(inside, fine_cost, coarse_cost), 0.0, COST_MAX)


def _interpolate_cost(patch, center, cell, xy):
    size = patch.shape[1]
    index = (xy - center[:, None]) / cell + size / 2 - 0.5
    inner = jnp.clip(index, 0.0, size - 1.0)
    low = jnp.minimum(jnp.floor(inner), size - 2).astype(i32)
    i, j = low[..., 0], low[..., 1]
    wi, wj = inner[..., 0] - i, inner[..., 1] - j
    nodes = patch.reshape((len(patch), -1))
    # unreachable nodes carry no weight; a point on one takes the nearest reachable corner
    total, weights, nearest = 0.0, 0.0, jnp.inf
    for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
        cost = jnp.take_along_axis(nodes, (i + a) * size + j + b, 1)
        weight = (wi if a else 1 - wi) * (wj if b else 1 - wj)
        reachable = cost < COST_UNREACHABLE
        total += jnp.where(reachable, cost, 0.0) * weight
        weights += weight * reachable
        distance = cell * jnp.sqrt((a - wi) ** 2 + (b - wj) ** 2)
        nearest = jnp.minimum(nearest, jnp.where(reachable, cost + distance, jnp.inf))
    cost = jnp.where(weights > 1e-9, total / jnp.maximum(weights, 1e-9), nearest)
    outside = cell * jnp.sqrt(((index - inner) ** 2).sum(-1))
    return jnp.minimum(cost + outside, COST_BLOCKED), (index == inner).all(-1)


def step_pose(pose, velocity, yaw_rate, action, start_yaw):
    """Pose, velocity and yaw rate after one control step of an action."""
    action = jnp.clip(action, -1.0, 1.0)
    xy, yaw = pose[:, :2], pose[:, 2]
    command = rotate(SPEED_SCALE * action[:, :2], yaw)
    velocity = velocity + SPEED_RATE * (SPEED_GAIN * command - velocity)
    xy = xy + velocity * TIME_STEP
    error = wrap_angle(jnp.arctan2(action[:, 4], action[:, 3]) - start_yaw - yaw)
    yaw_rate = yaw_rate + YAW_RATE * (YAW_GAIN * jnp.sin(error) - yaw_rate)
    yaw = wrap_angle(yaw + yaw_rate * TIME_STEP)
    return jnp.concatenate([xy, yaw[:, None]], -1), velocity, yaw_rate


def step_altitude(error, climb, command):
    """Altitude error to the goal and climb rate after one control step."""
    command = CLIMB_SCALE * jnp.clip(command, -1.0, 1.0)
    climb = climb + CLIMB_RATE * (CLIMB_GAIN * command - climb)
    return error - climb * TIME_STEP, climb


def cap_progress(progress, step_length, weight, cap):
    """Limit the progress reward to the distance flown."""
    limit = weight * cap * (step_length + PROGRESS_SLACK)
    return jnp.clip(progress, -limit, limit)


def wall_distance(occupied, center, xy):
    """Distance from points (N, M, 2) to the nearest mapped wall cell around them."""
    N, size, _ = occupied.shape
    cell = jnp.floor((xy - center[:, None]) / FINE + size / 2).astype(i32)
    cells = cell[:, :, None] + WALL_WINDOW
    inside = ((cells >= 0) & (cells < size)).all(-1)
    clipped = jnp.clip(cells, 0, size - 1)
    index = (clipped[..., 0] * size + clipped[..., 1]).reshape((N, -1))
    wall = jnp.take_along_axis(occupied.reshape((N, -1)), index, 1).reshape(inside.shape) & inside
    centers = center[:, None, None] + (cells - size / 2 + 0.5) * FINE
    distance = jnp.sqrt(((xy[:, :, None] - centers) ** 2).sum(-1))
    return jnp.min(jnp.where(wall, distance, NO_WALL), -1)


def end_at_walls(con, rew, shaping, distance, radius, softness, crash_reward):
    """Add the shaping reward and end rollouts at mapped walls; also the contact probability."""
    # ended: contact so far; prob: contact at this step given none before
    contact = jax.nn.sigmoid((radius - distance) / softness).at[:, 0].set(0.0)
    ended = jax.lax.cummax(contact, axis=1)
    before = jnp.concatenate([jnp.zeros_like(ended[:, :1]), ended[:, :-1]], 1)
    first = ended - before
    prob = _contact_prob(first, 1.0 - before)
    con = con * jnp.where(1.0 - before > EPSILON, 1.0 - prob, 0.0)
    rew = ((1.0 - prob) * rew + prob * jnp.minimum(rew, crash_reward)) + shaping
    return con, rew, _contact_prob(first, 1.0 - (ended - first))


def _contact_prob(first, alive):
    prob = jnp.where(alive > EPSILON, first / jnp.maximum(alive, EPSILON), 0.0)
    return jnp.clip(prob, 0.0, 1.0)


def potential(cost, altitude_error):
    """Distance left to the goal sphere along the cost-to-go and the altitude error."""
    distance = jnp.sqrt(cost * cost + altitude_error * altitude_error)
    return jnp.maximum(distance - GOAL_RADIUS, 0.0)


def goal_distance(xy, goal, altitude_error):
    """Straight distance from points (N, M, 2) to the goal (N, 2)."""
    dx, dy = goal[:, None, 0] - xy[..., 0], goal[:, None, 1] - xy[..., 1]
    return jnp.sqrt(dx * dx + dy * dy + altitude_error * altitude_error)


def goal_fade(distance):
    """Factor that switches the forward cone off near the goal."""
    return jnp.clip((distance - FADE_START) / FADE_WIDTH, 0.0, 1.0)


def forward_cone_penalty(velocity, weight, angle, min_speed):
    """Penalty on the velocity (forward, left) that leaves the forward cone."""
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    forward, side = velocity[..., 0], jnp.abs(velocity[..., 1])
    speed = jnp.sqrt(forward * forward + side * side)
    # distance of the velocity vector to the cone: to its edge, or to its apex when behind it
    outside = side * cos - forward * sin
    along = forward * cos + side * sin
    excess = jnp.where(outside > 0.0, jnp.where(along >= 0.0, outside, speed), 0.0)
    gate = jnp.clip((speed - min_speed) / min_speed, 0.0, 1.0)
    return -weight * TIME_STEP * gate * excess


def end_at_goal(con, rew, distance, wall_hit, payoff):
    """Pay the arrival and end rollouts where they first enter the goal sphere."""
    inside = f32(distance < GOAL_RADIUS).at[:, 0].set(0.0)
    reached = jax.lax.cummax(inside, axis=1)
    before = jnp.concatenate([jnp.zeros_like(reached[:, :1]), reached[:, :-1]], 1)
    return con * (1.0 - reached), rew + (1.0 - wall_hit) * (reached - before) * payoff


def value_bound(distance, potential, speed, climb, weight, gamma):
    """Upper bound of the value: the fastest possible arrival and all remaining progress."""
    steps = _fewest_steps(jnp.maximum(distance - GOAL_RADIUS, 0.0), speed, climb)
    discount = jnp.exp(jnp.maximum(steps - 1.0, 0.0) * math.log(gamma))
    return discount * GOAL_REWARD + weight * potential


def _fewest_steps(gap, speed, climb):
    # the pose prior bounds both speeds; past the table the larger of start and limit applies
    top_speed = SPEED_GAIN * SPEED_SCALE * math.sqrt(2.0)
    top_climb = CLIMB_GAIN * CLIMB_SCALE
    speeds = top_speed + (speed[..., None] - top_speed) * _decay(SPEED_RATE)
    climbs = top_climb + (climb[..., None] - top_climb) * _decay(CLIMB_RATE)
    reach = TIME_STEP * jnp.cumsum(jnp.sqrt(speeds * speeds + climbs * climbs), -1)
    count = jnp.sum(f32(reach < gap[..., None]), -1)
    speed, climb = jnp.maximum(speeds[..., -1], top_speed), jnp.maximum(climbs[..., -1], top_climb)
    late = jnp.ceil((gap - reach[..., -1]) / (TIME_STEP * jnp.sqrt(speed * speed + climb * climb)))
    steps = jnp.where(count < BOUND_STEPS, count + 1.0, BOUND_STEPS + late)
    return jnp.where(gap > 0.0, steps, 0.0)


def _decay(rate):
    return np.cumprod(np.full(BOUND_STEPS, 1.0 - rate)).astype(np.float32)
