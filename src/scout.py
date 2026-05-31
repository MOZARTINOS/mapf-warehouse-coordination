"""Scout recorder: saves every game state for offline analysis."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import orjson


class Scout:
    """Records all game rounds for offline optimization."""

    def __init__(self) -> None:
        self._rounds: list[dict] = []
        self._game_over: dict | None = None

    def record_state(self, raw_data: dict) -> None:
        self._rounds.append(raw_data)

    def record_game_over(self, data: dict) -> None:
        self._game_over = data

    def save(self, map_name: str = "unknown") -> str:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        filename = f"scout_{map_name}_{today}.json"
        filepath = os.path.join(os.path.dirname(__file__), "logs", filename)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        # Extract key data for offline optimization
        scout_data = {
            "map_name": map_name,
            "date": today,
            "total_rounds": len(self._rounds),
            "game_over": self._game_over,
            "rounds": self._rounds,
        }

        # First round has full grid info
        if self._rounds:
            first = self._rounds[0]
            scout_data["grid"] = first.get("grid")
            scout_data["drop_off"] = first.get("drop_off")

            # Extract all unique orders seen
            all_orders = []
            seen_order_ids = set()
            for r in self._rounds:
                for order in r.get("orders", []):
                    if order["id"] not in seen_order_ids:
                        seen_order_ids.add(order["id"])
                        all_orders.append(order)
            scout_data["all_orders_seen"] = all_orders

            # Extract all items (from round 0 — items don't move)
            scout_data["all_items"] = first.get("items", [])

        with open(filepath, "wb") as f:
            f.write(orjson.dumps(scout_data, option=orjson.OPT_INDENT_2))

        return filepath
