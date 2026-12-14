"""Arena geometry, rotations and the state observation."""

import numpy as np

ARENA = 12.0
OBSTACLE_HEIGHT = 3.5
HFOV = np.deg2rad(87.0)
DEPTH_MIN, DEPTH_MAX = 0.6, 6.0


def wall_boxes():
    """Boxes (cx, cy, hx, hy, yaw) of the outer wall, inner faces at |x|, |y| = ARENA."""
    half = 0.1
    center, length = ARENA + half, ARENA + 2 * half
    return np.array([
        [0.0, center, length, half, 0.0],
        [0.0, -center, length, half, 0.0],
        [center, 0.0, half, length, 0.0],
        [-center, 0.0, half, length, 0.0],
    ])


def obstacle_distance(xy, boxes):
    """Signed horizontal distance from a point to the nearest box."""
    dx, dy = xy[0] - boxes[:, 0], xy[1] - boxes[:, 1]
    c, s = np.cos(boxes[:, 4]), np.sin(boxes[:, 4])
    qx = np.abs(c * dx + s * dy) - boxes[:, 2]
    qy = np.abs(-s * dx + c * dy) - boxes[:, 3]
    outside = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
    return (outside + np.minimum(np.maximum(qx, qy), 0)).min()


def yaw_quaternion(yaw):
    """Quaternion (w, x, y, z) of a rotation about the vertical axis."""
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def yaw_of(quaternion):
    """Heading angle of a quaternion (w, x, y, z)."""
    w, x, y, z = quaternion
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rotation_matrix(quaternion):
    """Body-to-world rotation matrix of a quaternion (w, x, y, z)."""
    w, x, y, z = quaternion
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def state_vector(position, quaternion, velocity, body_rate_world, goal, goal_height):
    """Goal direction and distances, velocity in the heading frame, body rates and attitude."""
    yaw = yaw_of(quaternion)
    c, s = np.cos(yaw), np.sin(yaw)

    def to_heading(vector):
        x, y, z = vector
        return np.array([c * x + s * y, -s * x + c * y, z])

    to_goal = np.array([goal[0] - position[0], goal[1] - position[1], goal_height - position[2]])
    direction = to_heading(to_goal) / max(np.linalg.norm(to_goal), 1e-6)
    distances = [np.hypot(to_goal[0], to_goal[1]), to_goal[2]]
    body_rate = rotation_matrix(quaternion).T @ body_rate_world
    state = np.concatenate([direction, distances, to_heading(velocity), body_rate, quaternion])
    return state.astype(np.float32)


def encode_depth(depth):
    """Depth in meters as 8-bit values; outside the sensor range it becomes the maximum."""
    depth = np.where((depth >= DEPTH_MIN) & (depth <= DEPTH_MAX), depth, DEPTH_MAX)
    scaled = (depth - DEPTH_MIN) / (DEPTH_MAX - DEPTH_MIN) * 255
    return np.round(scaled).astype(np.uint8)[..., None]
