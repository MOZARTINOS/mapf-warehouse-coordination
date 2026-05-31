"""Lightweight PIBT diagnostics logger.

This local implementation is intentionally small and non-intrusive. It tracks
how often desired movement actions are converted to waits by PIBT.
"""

from __future__ import annotations


class PIBTLogger:
    """Collect basic PIBT effectiveness counters."""

    def __init__(self) -> None:
        self._rounds_logged = 0
        self._desired_moves = 0
        self._resolved_waits = 0
        self._resolved_moves = 0

    def log_round(
        self,
        round_num: int,
        desired: dict[int, str],
        resolved: dict[int, str],
        bot_positions: dict[int, tuple[int, int]],
    ) -> None:
        _ = round_num
        _ = bot_positions
        self._rounds_logged += 1
        self._desired_moves += len(desired)
        for bot_id in desired:
            action = resolved.get(bot_id, "wait")
            if action == "wait":
                self._resolved_waits += 1
            else:
                self._resolved_moves += 1

    def get_summary(self) -> dict[str, float | int]:
        total = self._resolved_moves + self._resolved_waits
        wait_pct = (self._resolved_waits / total * 100.0) if total else 0.0
        move_pct = (self._resolved_moves / total * 100.0) if total else 0.0
        return {
            "rounds_logged": self._rounds_logged,
            "desired_moves": self._desired_moves,
            "resolved_moves": self._resolved_moves,
            "resolved_waits": self._resolved_waits,
            "wait_pct": round(wait_pct, 2),
            "move_pct": round(move_pct, 2),
        }
