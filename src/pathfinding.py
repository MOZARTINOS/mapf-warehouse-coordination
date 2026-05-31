"""Deterministic grid pathfinding helpers and cache.

This local shim provides the subset of pathfinding API used by the
challenge bot files in this folder.
"""

from __future__ import annotations

from collections import deque

Pos = tuple[int, int]

# Keep direction order stable for deterministic tie-breaking.
DIRECTIONS: tuple[Pos, ...] = ((0, -1), (0, 1), (-1, 0), (1, 0))


def _in_bounds(pos: Pos, width: int, height: int) -> bool:
    x, y = pos
    return 0 <= x < width and 0 <= y < height


def find_adjacent_walkable(
    shelf_pos: Pos,
    blocked: frozenset[Pos],
    width: int,
    height: int,
) -> list[Pos]:
    """Return walkable adjacent cells around a shelf position."""
    out: list[Pos] = []
    sx, sy = shelf_pos
    for dx, dy in DIRECTIONS:
        cand = (sx + dx, sy + dy)
        if _in_bounds(cand, width, height) and cand not in blocked:
            out.append(cand)
    return out


def path_to_action(current: Pos, nxt: Pos) -> str:
    """Convert adjacent move into action string."""
    dx = nxt[0] - current[0]
    dy = nxt[1] - current[1]
    mapping = {
        (0, -1): "move_up",
        (0, 1): "move_down",
        (-1, 0): "move_left",
        (1, 0): "move_right",
    }
    action = mapping.get((dx, dy))
    if action is None:
        raise ValueError(f"Non-adjacent move: {current} -> {nxt}")
    return action


def _reconstruct_first_path_step(
    start: Pos,
    goal: Pos,
    parents: dict[Pos, Pos],
) -> list[Pos]:
    if goal not in parents:
        return []
    cur = goal
    rev: list[Pos] = []
    while cur != start:
        rev.append(cur)
        cur = parents[cur]
    rev.reverse()
    return rev


def bfs(
    start: Pos,
    goal: Pos,
    blocked: frozenset[Pos] | set[Pos],
    width: int,
    height: int,
) -> list[Pos]:
    """Shortest path (BFS), returned as steps excluding start."""
    if start == goal:
        return []
    blocked_set = blocked if isinstance(blocked, set) else set(blocked)
    if goal in blocked_set:
        return []

    q: deque[Pos] = deque([start])
    parents: dict[Pos, Pos] = {start: start}

    while q:
        cur = q.popleft()
        for dx, dy in DIRECTIONS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if not _in_bounds(nxt, width, height):
                continue
            if nxt in blocked_set or nxt in parents:
                continue
            parents[nxt] = cur
            if nxt == goal:
                return _reconstruct_first_path_step(start, goal, parents)
            q.append(nxt)

    return []


class PathCache:
    """Distance-map cache for a static blocked grid."""

    def __init__(self, width: int, height: int, blocked: frozenset[Pos]):
        self.width = width
        self.height = height
        self.blocked = blocked
        self._dist_maps: dict[Pos, dict[Pos, int]] = {}

    def get_distance_map(self, goal: Pos) -> dict[Pos, int]:
        """Return BFS distance from every reachable cell to goal."""
        goal_t = tuple(goal)
        cached = self._dist_maps.get(goal_t)
        if cached is not None:
            return cached

        if goal_t in self.blocked or not _in_bounds(goal_t, self.width, self.height):
            self._dist_maps[goal_t] = {}
            return self._dist_maps[goal_t]

        q: deque[Pos] = deque([goal_t])
        dist: dict[Pos, int] = {goal_t: 0}
        while q:
            cur = q.popleft()
            cur_d = dist[cur]
            for dx, dy in DIRECTIONS:
                nxt = (cur[0] + dx, cur[1] + dy)
                if not _in_bounds(nxt, self.width, self.height):
                    continue
                if nxt in self.blocked or nxt in dist:
                    continue
                dist[nxt] = cur_d + 1
                q.append(nxt)

        self._dist_maps[goal_t] = dist
        return dist

    def distance(self, start: Pos, goal: Pos) -> int | None:
        """Shortest path length between start and goal, or None if unreachable."""
        if start == goal:
            return 0
        dist_map = self.get_distance_map(tuple(goal))
        return dist_map.get(tuple(start))

    def get_path(self, start: Pos, goal: Pos) -> list[Pos]:
        """Shortest path as steps excluding start."""
        return bfs(tuple(start), tuple(goal), self.blocked, self.width, self.height)

    def next_step(self, start: Pos, goal: Pos) -> Pos | None:
        """Return first step along shortest path, or None."""
        path = self.get_path(start, goal)
        if path:
            return path[0]
        return None
