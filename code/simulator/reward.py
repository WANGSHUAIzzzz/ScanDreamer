"""Reward and termination of one control step."""

import numpy as np

from simulator.geometry import obstacle_distance

COLLISION_DISTANCE = 0.3
GOAL_RADIUS = 1.0
MIN_HEIGHT, MAX_HEIGHT = 0.3, 3.2
SAFE_DISTANCE = 1.0
PROGRESS_WEIGHT, SAFETY_WEIGHT, HEIGHT_WEIGHT = 10, 5, 2
GOAL_REWARD, COLLISION_REWARD = 100.0, -5.0


def step_reward(position, goal, goal_height, previous_distance, boxes):
    """Return the reward, its part without progress, the outcome and the goal distance."""
    distance = np.hypot(goal[0] - position[0], goal[1] - position[1])
    clearance = obstacle_distance(position, boxes)
    height_error = goal_height - position[2]
    outcome, bonus = None, 0.0
    if clearance < COLLISION_DISTANCE:
        outcome, bonus = "collision", COLLISION_REWARD
    elif np.hypot(distance, height_error) < GOAL_RADIUS:
        outcome, bonus = "goal", GOAL_REWARD
    elif not MIN_HEIGHT <= position[2] <= MAX_HEIGHT:
        outcome = "altitude"
    progress = PROGRESS_WEIGHT * (previous_distance - distance)
    safety = SAFETY_WEIGHT * -max(0.0, SAFE_DISTANCE - clearance) ** 2
    height = HEIGHT_WEIGHT * -height_error ** 2
    reward = progress + safety + height + bonus
    reward_rest = safety + height + bonus
    return reward, reward_rest, outcome, distance
