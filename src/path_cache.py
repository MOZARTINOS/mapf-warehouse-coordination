"""Per-bot BFS path cache with lightweight validity checks."""

from __future__ import annotations

Pos = tuple[int, int]


class PathCache:
    """Store and validate cached paths keyed by bot id."""

    def __init__(self) -> None:
        self._paths: dict[int, list[Pos]] = {}
        self._goals: dict[int, Pos] = {}
        self._hits = 0
        self._misses = 0
        self._invalidations = 0

    def get_next_step(
        self,
        bot_id: int,
        current_pos: Pos,
        goal: Pos,
        occupied: set[Pos],
    ) -> Pos | None:
        """Return cached next step when path is still valid, else None."""
        path = self._paths.get(bot_id)
        if path is None:
            self._misses += 1
            return None

        if self._goals.get(bot_id) != goal:
            self._misses += 1
            self.invalidate(bot_id)
            return None

        if len(path) < 2:
            self._misses += 1
            self.invalidate(bot_id)
            return None

        if path[0] != current_pos:
            self._misses += 1
            self.invalidate(bot_id)
            return None

        next_pos = path[1]
        if next_pos in occupied:
            self._misses += 1
            self.invalidate(bot_id)
            return None

        self._hits += 1
        return next_pos

    def store_path(self, bot_id: int, goal: Pos, path: list[Pos]) -> None:
        """Store a newly computed path (expected to include current position)."""
        self._goals[bot_id] = goal
        self._paths[bot_id] = list(path)

    def advance(self, bot_id: int) -> None:
        """Drop the first path position after the bot advances one step."""
        path = self._paths.get(bot_id)
        if not path:
            return
        path.pop(0)

    def invalidate(self, bot_id: int) -> None:
        """Clear cached goal/path for one bot."""
        existed = False
        if bot_id in self._paths:
            del self._paths[bot_id]
            existed = True
        if bot_id in self._goals:
            del self._goals[bot_id]
            existed = True
        if existed:
            self._invalidations += 1

    def invalidate_all(self) -> None:
        """Clear all cached paths/goals."""
        keys = set(self._paths) | set(self._goals)
        if not keys:
            return
        self._paths.clear()
        self._goals.clear()
        self._invalidations += len(keys)

    def stats(self) -> dict[str, int]:
        """Return cache usage counters."""
        return {
            "hits": self._hits,
            "misses": self._misses,
            "invalidations": self._invalidations,
            "cached_paths": len(self._paths),
        }
