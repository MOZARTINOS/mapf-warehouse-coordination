"""Offline simulator that replays scout logs with exact server rule matching.

Usage:
    # Verify against scout log (replay recorded actions):
    python offline_sim.py logs/scout_easy_fix1_2026-03-10.json

    # Programmatic use:
    from offline_sim import OfflineSim
    sim = OfflineSim.from_scout_log("logs/scout_*.json")
    plan = {0: {0: "move_up"}, 1: {0: "pick_up:item_3"}, ...}
    result = sim.run(plan)
    print(result["score"])
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from typing import Optional


Pos = tuple[int, int]


class OfflineSim:
    """Deterministic offline grocery bot simulator."""

    def __init__(
        self,
        width: int,
        height: int,
        walls: frozenset[Pos],
        shelf_items: list[dict],  # [{id, type, position}, ...]
        drop_off_zones: list[Pos],
        order_sequence: list[dict],  # [{id, items_required}, ...]
        bot_starts: list[dict],  # [{id, position}, ...]
        max_rounds: int,
        spawn_pos: Pos,
    ):
        self.width = width
        self.height = height
        self.walls = walls
        self.shelf_positions: dict[Pos, list[dict]] = {}
        for item in shelf_items:
            pos = tuple(item["position"])
            self.shelf_positions.setdefault(pos, []).append(item)
        self.drop_off_zones = set(drop_off_zones)
        self.order_sequence = order_sequence
        self.bot_starts = bot_starts
        self.max_rounds = max_rounds
        self.spawn_pos = spawn_pos

    @classmethod
    def from_scout_log(cls, path: str) -> "OfflineSim":
        with open(path) as f:
            data = json.load(f)

        r0 = data["rounds"][0]
        grid = r0["grid"]
        width = grid["width"]
        height = grid["height"]
        walls = frozenset(tuple(w) for w in grid["walls"])

        # Items from all_items (static shelf layout)
        shelf_items = data["all_items"]

        # Drop-off zones
        if r0.get("drop_off_zones"):
            drop_off_zones = [tuple(z) for z in r0["drop_off_zones"]]
        else:
            drop_off_zones = [tuple(r0["drop_off"])]

        # Order sequence
        order_sequence = [
            {"id": o["id"], "items_required": list(o["items_required"])}
            for o in data["all_orders_seen"]
        ]

        # Bot starting positions
        bot_starts = [
            {"id": b["id"], "position": tuple(b["position"])}
            for b in r0["bots"]
        ]

        max_rounds = data.get("total_rounds", r0.get("max_rounds", 300))

        # Spawn position = bottom-right inside border
        spawn_pos = (width - 2, height - 2)

        return cls(
            width, height, walls, shelf_items, drop_off_zones,
            order_sequence, bot_starts, max_rounds, spawn_pos,
        )

    def run(self, plan: dict[int, dict[int, str]]) -> dict:
        """Run simulation with a plan of actions.

        plan: {round_num: {bot_id: action_string}}
        action_string: "move_up", "move_down", "move_left", "move_right",
                        "pick_up:item_id", "drop_off", "wait"

        Returns: {score, items_delivered, orders_completed, rounds_used}
        """
        # Init bot state
        bots: dict[int, dict] = {}
        for b in self.bot_starts:
            bots[b["id"]] = {
                "position": b["position"],
                "inventory": [],
            }

        # Init order state
        active_idx = 0
        orders_delivered: list[Counter] = [
            Counter() for _ in self.order_sequence
        ]

        score = 0
        items_delivered = 0
        orders_completed = 0

        sorted_bot_ids = sorted(bots.keys())

        for rnd in range(self.max_rounds):
            if active_idx >= len(self.order_sequence):
                break

            round_actions = plan.get(rnd, {})

            # Resolve actions in bot ID order
            for bot_id in sorted_bot_ids:
                bot = bots[bot_id]
                action_str = round_actions.get(bot_id, "wait")

                result = self._resolve_action(
                    bot, bot_id, action_str, bots, sorted_bot_ids,
                    active_idx, orders_delivered,
                )

                if result.get("delivered"):
                    items_delivered += result["delivered"]
                    score += result["delivered"]

                if result.get("order_completed"):
                    orders_completed += result["order_completed"]
                    score += result["order_completed"] * 5
                    active_idx += result["order_completed"]
                    if active_idx >= len(self.order_sequence):
                        break

        return {
            "score": score,
            "items_delivered": items_delivered,
            "orders_completed": orders_completed,
            "rounds_used": self.max_rounds,
        }

    def _resolve_action(
        self,
        bot: dict,
        bot_id: int,
        action_str: str,
        bots: dict[int, dict],
        sorted_bot_ids: list[int],
        active_idx: int,
        orders_delivered: list[Counter],
    ) -> dict:
        """Resolve a single bot action. Mutates bot state in place.

        Returns dict with optional 'delivered' and 'order_completed' counts.
        """
        result: dict = {}
        pos = bot["position"]

        if action_str.startswith("pick_up:"):
            item_id = action_str.split(":", 1)[1]
            self._do_pickup(bot, item_id)

        elif action_str == "drop_off":
            if pos in self.drop_off_zones:
                d, oc = self._do_dropoff(
                    bot, active_idx, orders_delivered, bots, sorted_bot_ids,
                )
                if d > 0:
                    result["delivered"] = d
                if oc > 0:
                    result["order_completed"] = oc

        elif action_str.startswith("move_"):
            self._do_move(bot, bot_id, action_str, bots, sorted_bot_ids)

        # "wait" or invalid = do nothing

        return result

    def _do_move(
        self,
        bot: dict,
        bot_id: int,
        action: str,
        bots: dict[int, dict],
        sorted_bot_ids: list[int],
    ) -> None:
        x, y = bot["position"]
        dx, dy = {
            "move_up": (0, -1),
            "move_down": (0, 1),
            "move_left": (-1, 0),
            "move_right": (1, 0),
        }.get(action, (0, 0))

        nx, ny = x + dx, y + dy
        new_pos = (nx, ny)

        # Bounds check
        if not (0 <= nx < self.width and 0 <= ny < self.height):
            return
        # Wall/shelf check
        if new_pos in self.walls:
            return
        # Shelf check (shelves are impassable)
        shelf_positions_set = set(self.shelf_positions.keys())
        if new_pos in shelf_positions_set:
            return
        # Collision check (spawn exempt)
        if new_pos != self.spawn_pos:
            for other_id in sorted_bot_ids:
                if other_id != bot_id and bots[other_id]["position"] == new_pos:
                    return

        bot["position"] = new_pos

    def _do_pickup(self, bot: dict, item_id: str) -> None:
        # Inventory full?
        if len(bot["inventory"]) >= 3:
            return

        # Find item in registry
        item = None
        for slist in self.shelf_positions.values():
            for s in slist:
                if s["id"] == item_id:
                    item = s
                    break
            if item:
                break

        if not item:
            return

        # Adjacency check (Manhattan distance 1)
        shelf_pos = tuple(item["position"])
        bx, by = bot["position"]
        sx, sy = shelf_pos
        if abs(bx - sx) + abs(by - sy) != 1:
            return

        bot["inventory"].append(item["type"])

    def _do_dropoff(
        self,
        bot: dict,
        active_idx: int,
        orders_delivered: list[Counter],
        bots: dict[int, dict],
        sorted_bot_ids: list[int],
    ) -> tuple[int, int]:
        """Process drop_off with auto-deliver cascading.

        Returns (total_items_delivered, total_orders_completed).
        """
        total_delivered = 0
        total_completed = 0

        while active_idx + total_completed < len(self.order_sequence):
            oidx = active_idx + total_completed
            order = self.order_sequence[oidx]
            required = Counter(order["items_required"])
            already = orders_delivered[oidx]
            remaining = required - already

            if not remaining:
                break

            # Deliver matching items from this bot's inventory
            new_inv = []
            for item_type in bot["inventory"]:
                if remaining.get(item_type, 0) > 0:
                    remaining[item_type] -= 1
                    already[item_type] += 1
                    total_delivered += 1
                else:
                    new_inv.append(item_type)
            bot["inventory"] = new_inv

            # Check if order complete
            if already == required:
                total_completed += 1
                # Continue loop: dropping bot's remaining inventory
                # is re-checked against the next order (cascade)
            else:
                break

        return total_delivered, total_completed



def infer_actions_from_log(data: dict) -> dict[int, dict[int, str]]:
    """Infer bot actions from consecutive round states in a scout log."""
    rounds = data["rounds"]
    plan: dict[int, dict[int, str]] = {}

    for i in range(len(rounds) - 1):
        r_cur = rounds[i]
        r_next = rounds[i + 1]
        rnd = r_cur["round"]
        actions: dict[int, str] = {}

        bots_cur = {b["id"]: b for b in r_cur["bots"]}
        bots_next = {b["id"]: b for b in r_next["bots"]}

        for bot_id in sorted(bots_cur.keys()):
            bc = bots_cur[bot_id]
            bn = bots_next[bot_id]
            pos_c = tuple(bc["position"])
            pos_n = tuple(bn["position"])
            inv_c = list(bc["inventory"])
            inv_n = list(bn["inventory"])

            # Check if inventory grew (pickup happened)
            if len(inv_n) > len(inv_c):
                # Find which item was picked up
                new_items = list(inv_n)
                for it in inv_c:
                    if it in new_items:
                        new_items.remove(it)
                # Find item_id: must be adjacent shelf with matching type
                picked_type = new_items[0] if new_items else None
                if picked_type:
                    item_id = _find_item_id(
                        r_cur["items"], pos_c, picked_type,
                    )
                    if item_id:
                        actions[bot_id] = f"pick_up:{item_id}"
                        continue

            # Check if score increased or inventory decreased at drop-off
            score_c = r_cur.get("score", 0)
            score_n = r_next.get("score", 0)
            drop_off = tuple(r_cur["drop_off"])
            drop_off_zones_raw = r_cur.get("drop_off_zones")
            if drop_off_zones_raw:
                dz = {tuple(z) for z in drop_off_zones_raw}
            else:
                dz = {drop_off}

            if (
                pos_c in dz
                and pos_n in dz
                and (score_n > score_c or len(inv_n) < len(inv_c))
            ):
                actions[bot_id] = "drop_off"
                continue

            # Check movement
            if pos_n != pos_c:
                dx = pos_n[0] - pos_c[0]
                dy = pos_n[1] - pos_c[1]
                move_map = {
                    (0, -1): "move_up",
                    (0, 1): "move_down",
                    (-1, 0): "move_left",
                    (1, 0): "move_right",
                }
                action = move_map.get((dx, dy), "wait")
                actions[bot_id] = action
                continue

            actions[bot_id] = "wait"

        plan[rnd] = actions

    return plan


def _find_item_id(
    items: list[dict], bot_pos: Pos, item_type: str,
) -> Optional[str]:
    """Find item_id of an adjacent shelf item matching the type."""
    bx, by = bot_pos
    for item in items:
        ix, iy = item["position"]
        if item["type"] == item_type and abs(bx - ix) + abs(by - iy) == 1:
            return item["id"]
    return None


def main():
    if len(sys.argv) < 2:
        print("Usage: python offline_sim.py <scout_log.json>")
        sys.exit(1)

    path = sys.argv[1]
    with open(path) as f:
        data = json.load(f)

    # Build simulator
    sim = OfflineSim.from_scout_log(path)

    # Infer actions from the scout log
    plan = infer_actions_from_log(data)

    # Run simulation
    result = sim.run(plan)

    # Compare with actual — use last round state as ground truth
    # (game_over may include final-round actions we can't infer)
    actual = data["game_over"]
    last_state_score = data["rounds"][-1]["score"]
    last_round_delta = actual["score"] - last_state_score

    print(f"{'':30s}  {'Actual':>8s}  {'Simulated':>9s}  {'Match':>5s}")
    print(f"{'-' * 60}")
    for key in ["score", "items_delivered", "orders_completed"]:
        a = actual.get(key, "?")
        s = result.get(key, "?")
        match = "OK" if a == s else "FAIL"
        print(f"  {key:28s}  {str(a):>8s}  {str(s):>9s}  {match:>5s}")

    if (
        result["score"] == actual["score"]
        and result["items_delivered"] == actual["items_delivered"]
        and result["orders_completed"] == actual["orders_completed"]
    ):
        print(f"\n  === EXACT MATCH ===")
    elif last_round_delta > 0 and result["score"] == last_state_score:
        print(f"\n  === MATCH (last-round actions not inferrable, "
              f"+{last_round_delta} in final round) ===")
    else:
        print(f"\n  === MISMATCH -- needs debugging ===")


if __name__ == "__main__":
    main()
