"""Scan-memory map built from depth images, and the geodesic cost-to-go planned on it."""

import collections

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from simulator.geometry import DEPTH_MAX, DEPTH_MIN, HFOV, rotation_matrix

FINE, NODE, COARSE = 0.15, 0.3, 0.6  # cell sizes in meters
FINE_SIZE, COARSE_SIZE, COST_SIZE = 64, 56, 48  # patch sides in cells
BLOCK, POOL = 32, 4  # fine cells per block side and per coarse cell side
COST_BLOCKED = 99.0

IMAGE_HEIGHT, IMAGE_WIDTH = 48, 80
NO_HIT = DEPTH_MAX - 1e-4
CAMERA_OFFSET = np.array([0.15, 0.0, 0.0])
OBSTACLE_LOW, OBSTACLE_HIGH = 0.25, 3.4
FREE_STOP = 0.1
FLOWN_RADIUS = 0.3

LOG_ODDS_FREE, LOG_ODDS_HIT = -0.4, 0.85
LOG_ODDS_MIN, LOG_ODDS_MAX = -2.0, 3.5
LOG_ODDS_OCCUPIED = 0.5

CORE_RADIUS, SAFE_RADIUS = 0.3, 0.8  # clearance from occupied cells: blocked below, free above
CLEARANCE_COST, BLOCKED_COST = 2.0, 3.0
UPDATE_EVERY = 10  # steps
GRID_MARGIN = 10  # planner nodes around the mapped area
PAD = 6  # fine cells read around the planner grid

_FOCAL = (IMAGE_WIDTH / 2) / np.tan(HFOV / 2)
_U, _V = np.meshgrid(np.arange(IMAGE_WIDTH) + 0.5, np.arange(IMAGE_HEIGHT) + 0.5)
PIXEL_RAYS = np.stack(
    [np.ones_like(_U), -(_U - IMAGE_WIDTH / 2) / _FOCAL, -(_V - IMAGE_HEIGHT / 2) / _FOCAL], -1)
COLUMN_RAYS = PIXEL_RAYS[0] * [1.0, 1.0, 0.0]
COLUMNS = np.arange(IMAGE_WIDTH)
RAY_STEPS = np.arange(0.0, DEPTH_MAX + 1e-9, FINE / 2)

_KEY_OFFSET, _KEY_BASE = 1 << 20, 1 << 21


def _encode(i, j):
    return (i + _KEY_OFFSET) * _KEY_BASE + (j + _KEY_OFFSET)


def _decode(key):
    return key // _KEY_BASE - _KEY_OFFSET, key % _KEY_BASE - _KEY_OFFSET


def _cell_keys(xy):
    cells = np.floor(xy / FINE).astype(np.int64)
    return np.unique(_encode(cells[:, 0], cells[:, 1]))


def _nearest(xy, size):
    return np.round(xy / size).astype(np.int64)


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class _Block:
    """Fine cells (occupied, known, flown) and coarse cells (occupied, known), 0 to 255."""

    def __init__(self):
        self.log_odds = np.zeros((BLOCK, BLOCK), np.float32)
        self.fine = np.zeros((BLOCK, BLOCK, 3), np.uint8)
        self.coarse = np.zeros((BLOCK // POOL, BLOCK // POOL, 2), np.uint8)

    def update(self, i, j, change):
        """Add log-odds to cells; return whether one became occupied."""
        free = self.fine[i, j, 0] == 0  # an occupied cell stays occupied
        i, j = i[free], j[free]
        odds = np.clip(self.log_odds[i, j] + change[free], LOG_ODDS_MIN, LOG_ODDS_MAX)
        occupied = odds > LOG_ODDS_OCCUPIED
        self.log_odds[i, j] = odds
        self.fine[i, j, 0] = 255 * occupied
        self.fine[i, j, 1] = 255 * (odds != 0)
        side = BLOCK // POOL
        total = self.fine[..., :2].reshape(side, POOL, side, POOL, 2).sum((1, 3), dtype=np.uint32)
        self.coarse[:] = (total + 8) // 16
        return bool(occupied.any())


class ScanMap:
    """Occupancy map built online from depth and pose, in the take-off frame."""

    def reset(self, position, yaw, goal):
        """Clear the map and place its frame at the take-off pose."""
        self.start_yaw = float(_wrap(yaw))
        c, s = np.cos(self.start_yaw), np.sin(self.start_yaw)
        self._origin = position[:2].copy()
        self._rotation = np.array([[c, s], [-s, c]])
        self.goal = self.to_start(goal)
        self.position = np.zeros(2)
        self.version = 0
        self.blocks = collections.defaultdict(_Block)
        self.low = self.high = np.zeros(2, np.int64)  # range of the cells written so far

    def to_start(self, xy):
        """Arena to take-off frame."""
        return (xy - self._origin) @ self._rotation.T

    def yaw_to_start(self, yaw):
        """World yaw to take-off frame."""
        return float(_wrap(yaw - self.start_yaw))

    def write(self, depth, position, quaternion):
        """Add one depth image in meters, taken at the given pose."""
        depth = np.clip(np.asarray(depth, np.float64), DEPTH_MIN, DEPTH_MAX)
        rotation = rotation_matrix(quaternion / np.linalg.norm(quaternion))
        camera = position + rotation @ CAMERA_OFFSET
        rays = PIXEL_RAYS @ rotation.T
        points = depth[..., None] * rays
        height = camera[2] + points[..., 2]

        # full range means far or closer than the sensor's minimum: no evidence of free space
        seen = depth < NO_HIT
        obstacle = seen & (height >= OBSTACLE_LOW) & (height <= OBSTACLE_HIGH)
        distance = np.where(obstacle, np.hypot(points[..., 0], points[..., 1]), np.inf)
        row = distance.argmin(0)
        distance = distance[row, COLUMNS]
        hit = np.isfinite(distance)

        # a column without an obstacle is free as far as its rays stay in the height band
        with np.errstate(divide="ignore"):
            leave = np.maximum((OBSTACLE_HIGH - camera[2]) / rays[..., 2],
                               (OBSTACLE_LOW - camera[2]) / rays[..., 2])
        reach = np.minimum(depth, leave) * np.hypot(rays[..., 0], rays[..., 1])
        in_band = OBSTACLE_LOW <= camera[2] <= OBSTACLE_HIGH
        reach = np.where(seen & in_band, reach, 0.0).max(0)
        length = np.where(hit, distance - FREE_STOP, np.minimum(reach, DEPTH_MAX) + 1e-6)
        too_close = hit & (depth[row, COLUMNS] <= DEPTH_MIN + 1e-4)
        length = np.where(seen.any(0) & ~too_close, length, -1.0)

        ray = np.where(hit[:, None], points[row, COLUMNS, :2], (COLUMN_RAYS @ rotation.T)[:, :2])
        norm = np.maximum(np.hypot(ray[:, 0], ray[:, 1]), 1e-6)
        ray = (ray / norm[:, None]) @ self._rotation.T
        origin = self.to_start(camera[:2])
        samples = origin + RAY_STEPS[None, :, None] * ray[:, None, :]
        free = _cell_keys(samples[length[:, None] > RAY_STEPS])
        hits = _cell_keys(origin + distance[hit, None] * ray[hit])
        self._add_rays(np.setdiff1d(free, hits, assume_unique=True), hits)
        self.position = self.to_start(position[:2])
        self._add_flown()

    def _add_rays(self, free, hits):
        i, j = _decode(np.concatenate([free, hits]))
        if len(i) == 0:
            return
        change = np.repeat(np.float32([LOG_ODDS_FREE, LOG_ODDS_HIT]), [len(free), len(hits)])
        keys = _encode(i // BLOCK, j // BLOCK)
        changed = False
        for key in np.unique(keys).tolist():
            own = keys == key
            block = self.blocks[_decode(key)]
            changed |= block.update(i[own] % BLOCK, j[own] % BLOCK, change[own])
        self.version += changed
        self._grow((i.min(), j.min()), (i.max(), j.max()))

    def _add_flown(self):
        low = np.ceil((self.position - FLOWN_RADIUS) / FINE - 0.5 - 1e-9).astype(np.int64)
        high = np.floor((self.position + FLOWN_RADIUS) / FINE - 0.5 + 1e-9).astype(np.int64)
        for i in range(low[0], high[0] + 1):
            for j in range(low[1], high[1] + 1):
                self.blocks[i // BLOCK, j // BLOCK].fine[i % BLOCK, j % BLOCK, 2] = 255
        self._grow(low, high)

    def _grow(self, low, high):
        self.low, self.high = np.minimum(self.low, low), np.maximum(self.high, high)

    def fine_patch(self, xy):
        """Fine cells (occupied, known, flown) around a point, and the patch center."""
        k = _nearest(xy, FINE)
        corner = k - FINE_SIZE // 2
        return self._window("fine", *corner.tolist(), FINE_SIZE, FINE_SIZE), k * FINE

    def coarse_patch(self, xy):
        """Coarse cells (occupied, known) around a point, and the patch center."""
        k = _nearest(xy, COARSE)
        corner = k - COARSE_SIZE // 2
        return self._window("coarse", *corner.tolist(), COARSE_SIZE, COARSE_SIZE), k * COARSE

    def occupied_region(self, i0, j0, ni, nj):
        """Occupied cells in a rectangle of fine cells."""
        return self._window("fine", i0, j0, ni, nj)[..., 0] > 0

    def flown_region(self, i0, j0, ni, nj):
        """Flown cells in a rectangle of fine cells."""
        return self._window("fine", i0, j0, ni, nj)[..., 2] > 0

    def _window(self, layer, i0, j0, ni, nj):
        side, channels = (BLOCK, 3) if layer == "fine" else (BLOCK // POOL, 2)
        out = np.zeros((ni, nj, channels), np.uint8)
        for (bi, bj), block in self.blocks.items():
            i, j = bi * side, bj * side
            ia, ib = max(i0, i), min(i0 + ni, i + side)
            ja, jb = max(j0, j), min(j0 + nj, j + side)
            if ia < ib and ja < jb:
                cells = getattr(block, layer)
                out[ia - i0:ib - i0, ja - j0:jb - j0] = cells[ia - i:ib - i, ja - j:jb - j]
        return out


def _rings():
    """Fine cells around a node, grouped by distance to its center, far to near."""
    rings = {}
    for i in range(-PAD + 1, PAD + 1):
        for j in range(-PAD + 1, PAD + 1):
            distance = np.sqrt((i - 0.5) ** 2 + (j - 0.5) ** 2) * FINE
            if distance < SAFE_RADIUS:
                rings.setdefault(distance, []).append((i, j))
    return sorted(rings.items(), reverse=True)


def _knight_passes(a, b):
    """Nodes a knight move passes through."""
    if abs(a) == 1:
        return [(0, b // 2), (a, b // 2)]
    return [(a // 2, 0), (a // 2, b)]


RINGS = _rings()
_STRAIGHT = [(1, 0), (-1, 0), (0, 1), (0, -1)]
_DIAGONAL = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
_KNIGHT = [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]
# move -> nodes that must be passable on the way
SEARCH_MOVES = {move: [] for move in _STRAIGHT + _DIAGONAL}
SEARCH_MOVES.update({move: _knight_passes(*move) for move in _KNIGHT})
EXTENSION_MOVES = {move: [] for move in _STRAIGHT}
EXTENSION_MOVES.update({(a, b): [(a, 0), (0, b)] for a, b in _DIAGONAL})


def _square(corner, size):
    i, j = corner.astype(np.int64)
    return slice(i, i + size), slice(j, j + size)


def _patch_nodes(xy, margin):
    """Node range under the coarse patch around a point."""
    k = _nearest(xy, COARSE)
    half = COARSE_SIZE // 2 + margin
    return 2 * (k - half), 2 * (k + half)


def _shortest(start, passable, target, cost, moves):
    """Costs from the start values along moves from passable to target nodes."""
    nx, ny = start.shape
    passable, target, cost = (np.pad(array, 2) for array in (passable, target, cost))

    def shifted(array, a, b):
        return array[2 + a:2 + a + nx, 2 + b:2 + b + ny]

    valid, weight = [], []
    for (a, b), passes in moves.items():
        edge = shifted(passable, 0, 0) & shifted(target, a, b)
        for move in passes:
            edge = edge & shifted(passable, *move)
        valid.append(edge)
        weight.append((shifted(cost, 0, 0) + shifted(cost, a, b)) * (NODE * np.hypot(a, b) * 0.5))
    valid = np.stack(valid, -1)
    nodes = np.arange(nx * ny, dtype=np.int32).reshape(nx, ny, 1)
    nodes = nodes + np.array([a * ny + b for a, b in moves], np.int32)

    # one more node joins all starts with their values
    sources = np.flatnonzero(np.isfinite(start))
    data = np.concatenate([np.stack(weight, -1)[valid], np.maximum(start.ravel()[sources], 1e-9)])
    indices = np.concatenate([nodes[valid], sources]).astype(np.int32)
    indptr = np.cumsum(np.concatenate([[0], valid.sum(-1).ravel(), [len(sources)]]))
    n = nx * ny
    graph = csr_matrix((data, indices, indptr.astype(np.int32)), shape=(n + 1, n + 1))
    return dijkstra(graph, indices=n)[:n].reshape(nx, ny)


class GeodesicPlanner:
    """Cost-to-go to the goal on the scan map, unknown cells free."""

    def update(self, scan_map, step, force=False):
        """Replan if the map changed, the plan is old or the drone leaves the planned area."""
        if (force or scan_map.version != self.version or step - self.last_step >= UPDATE_EVERY
                or not self._covers(scan_map.position)):
            self._plan(scan_map)
            self.version, self.last_step = scan_map.version, step

    def cost_at(self, xy):
        """Cost-to-go at a point, COST_BLOCKED if the goal is unreachable."""
        node = xy / NODE - 0.5 - self._origin
        corner = np.floor(node)
        wa, wb = node - corner
        values = self._cost[_square(corner, 2)]
        weights = np.array([[(1 - wa) * (1 - wb), (1 - wa) * wb], [wa * (1 - wb), wa * wb]])
        valid = np.isfinite(values)
        total = float((weights * valid).sum())
        if total <= 1e-9:
            return COST_BLOCKED
        return min(float((np.where(valid, values, 0.0) * weights).sum()) / total, COST_BLOCKED)

    def coarse_patch(self, center):
        """Cost-to-go on the cells of the coarse map patch."""
        corner = 2 * (_nearest(center, COARSE) - COARSE_SIZE // 2) - self._origin
        values = self._cost[_square(corner, 2 * COARSE_SIZE)]
        values = values.reshape(COARSE_SIZE, 2, COARSE_SIZE, 2)
        valid = values < COST_BLOCKED
        count = valid.sum((1, 3))
        mean = np.where(valid, values, 0.0).sum((1, 3)) / np.maximum(count, 1)
        return np.where(count > 0, mean, COST_BLOCKED).astype(np.float32)

    def fine_patch(self, xy):
        """Cost-to-go on the planner nodes around a point, and the patch center."""
        k = _nearest(xy, NODE)
        values = self._cost[_square(k - COST_SIZE // 2 - self._origin, COST_SIZE)]
        return np.minimum(values, COST_BLOCKED).astype(np.float16), k * NODE

    def _covers(self, position):
        low, high = _patch_nodes(position, 0)
        return (low >= self._origin).all() and (high <= self._origin + self._cost.shape).all()

    def _grid(self, scan_map):
        goal = np.floor(scan_map.goal / NODE).astype(np.int64)
        patch_low, patch_high = _patch_nodes(scan_map.position, 2)
        low = np.minimum(np.minimum(goal, scan_map.low // 2) - GRID_MARGIN, patch_low)
        high = np.maximum(np.maximum(goal, scan_map.high // 2) + GRID_MARGIN + 1, patch_high)
        low, high = low // 4 * 4, -(-high // 4) * 4
        return low, (high - low).tolist()

    def _plan(self, scan_map):
        self._origin, (nx, ny) = self._grid(scan_map)
        i0, j0 = (2 * self._origin).tolist()
        occupied = scan_map.occupied_region(i0 - PAD, j0 - PAD, 2 * (nx + PAD), 2 * (ny + PAD))
        flown = scan_map.flown_region(i0, j0, 2 * nx, 2 * ny)
        flown = flown.reshape(nx, 2, ny, 2).all((1, 3))

        # nodes within the core radius of an occupied cell are blocked, farther ones cost more
        cost, core = np.ones((nx, ny)), np.zeros((nx, ny), bool)
        for distance, cells in RINGS:
            near = np.zeros((nx, ny), bool)
            for i, j in cells:
                near |= occupied[PAD + i:PAD + i + 2 * nx:2, PAD + j:PAD + j + 2 * ny:2]
            closeness = min((SAFE_RADIUS - distance) / (SAFE_RADIUS - CORE_RADIUS), 1.0)
            cost[near] = 1.0 + CLEARANCE_COST * (closeness * closeness)
            if distance < CORE_RADIUS:
                core |= near
        own = near  # the nearest ring: nodes that contain an occupied cell
        core &= own | ~flown
        goal = scan_map.goal / NODE - 0.5 - self._origin
        near_goal = _square(np.round(goal) - 2, 5)
        core[near_goal] &= own[near_goal]

        plan = self._search(goal, ~core, cost)
        # occupied nodes the drone flew through and that now enclose it are not real
        here = _square(np.floor(scan_map.position / NODE - 0.5 - self._origin), 2)
        sealed = flown & own
        if sealed.any() and not np.isfinite(plan[here]).any():
            own, core = own & ~sealed, core & ~sealed
            plan = self._search(goal, ~core, cost)
        self._cost = self._extend(plan, own, core)

    @staticmethod
    def _search(goal, passable, cost):
        a, b = np.ogrid[:passable.shape[0], :passable.shape[1]]
        distance = np.where(passable, NODE * np.hypot(a - goal[0], b - goal[1]), np.inf)
        start = np.full(passable.shape, np.inf)
        for square in (_square(np.floor(goal), 2), _square(np.round(goal) - 2, 5)):
            start[square] = distance[square]
            if np.isfinite(start).any():
                break
        return _shortest(start, passable, passable, cost, SEARCH_MOVES)

    @staticmethod
    def _extend(plan, own, core):
        """Continue the plan into blocked nodes without crossing an occupied one."""
        planned = np.isfinite(plan)
        target = ~own & ~planned
        if target.any():
            border = planned & ndimage.binary_dilation(target, np.ones((3, 3)))
            start = np.where(border, plan, np.inf)
            cost = np.where(core, BLOCKED_COST, 1.0)
            plan = np.where(target, _shortest(start, ~own, target, cost, EXTENSION_MOVES), plan)
        # an occupied node takes the higher side of a thin wall
        side = np.pad(plan, 1, constant_values=np.inf)
        side = np.stack([side[2:, 1:-1], side[:-2, 1:-1], side[1:-1, 2:], side[1:-1, :-2]])
        highest = np.where(np.isfinite(side), side, -np.inf).max(0)
        return np.where(own & np.isfinite(highest), highest + NODE, plan)


def map_observation(scan_map, planner, position, yaw):
    """Map and cost-to-go patches around the drone."""
    xy = scan_map.to_start(position[:2])
    map_fine, fine_center = scan_map.fine_patch(xy)
    map_coarse, coarse_center = scan_map.coarse_patch(xy)
    cost_fine, cost_center = planner.fine_patch(xy)
    # 0:2 fine center, 2:4 coarse center, 4:6 position, 6 yaw, 7 take-off yaw, 8:10 goal
    meta = [*fine_center, *coarse_center, *xy, scan_map.yaw_to_start(yaw), scan_map.start_yaw,
            *scan_map.goal]
    return {
        "map_fine": map_fine,
        "map_coarse": map_coarse,
        "cost_coarse": planner.coarse_patch(coarse_center),
        "cost_fine": cost_fine,
        "cost_fine_center": cost_center.astype(np.float32),
        "map_meta": np.array(meta, np.float32),
    }
