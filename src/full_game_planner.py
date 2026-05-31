"""Full-game standalone planner with foreknowledge + reactive greedy.

Two-phase planner for ALL rounds (up to 500 for Nightmare):

Phase 1 (FK): Uses complete knowledge of orders from scout log.
  - Foreknowledge-based item selection with per-round budget
  - PIBT collision resolution + one-way aisle preferences
  - Layer 4 stuck detection (>=5 bots)
  - Congestion penalty (nearby * 8 in +/-1x/+/-3y box)

Phase 2 (Reactive Greedy): After FK orders exhausted.
  - Greedy nearest-item assignment (engine.py logic for >=10 bots)
  - Centralized dispatcher (ring-based total-cost assignment)
  - Drop-off load balancing (queue_count * 2 penalty)
  - Engine.py congestion params (+/-1x/+/-4y, *10)
  - PIBT collision resolution + one-way aisles (shared with Phase 1)
  - Pre-pick pipeline (pick items for next order while delivering)

Note: Phase 2 actions won't change offline_sim scores (sim has no unknown
orders), but on live server they handle new orders the scout never saw.

Usage:
    python full_game_planner.py logs/scout_nightmare_2026-03-10.json
    python full_game_planner.py logs/scout_nightmare_2026-03-10.json -o plans/nightmare_full.json
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from typing import Optional

from pathfinding import PathCache, find_adjacent_walkable, path_to_action
from pibt import resolve_pibt, priority_by_role, reset_traffic_memory

Pos = tuple[int, int]


class FullGamePlanner:
    """FK planner with PIBT collision resolution and stuck detection."""

    def __init__(
        self,
        width: int,
        height: int,
        walls: frozenset[Pos],
        shelf_items: list[dict],
        drop_off_zones: list[Pos],
        order_sequence: list[dict],
        bot_starts: list[dict],
        max_rounds: int,
    ):
        self.width = width
        self.height = height
        self.walls = walls
        self.drop_off_zones = drop_off_zones
        self.order_sequence = order_sequence
        self.max_rounds = max_rounds
        self.num_bots = len(bot_starts)

        # Item registry
        self.items_by_type: dict[str, list[dict]] = {}
        self.item_by_id: dict[str, dict] = {}
        for item in shelf_items:
            t = item["type"]
            self.items_by_type.setdefault(t, [])
            self.items_by_type[t].append(item)
            self.item_by_id[item["id"]] = item

        # Blocked = walls + shelves
        shelf_positions = frozenset(tuple(i["position"]) for i in shelf_items)
        self.blocked = walls | shelf_positions

        # Path cache
        self.cache = PathCache(width, height, self.blocked)

        # Precompute adjacent walkable cells for each item
        self._item_adj: dict[str, list[Pos]] = {}
        for item_id, item in self.item_by_id.items():
            self._item_adj[item_id] = find_adjacent_walkable(
                tuple(item["position"]), self.blocked, self.width, self.height,
            )

        # Bot state
        self.bots: dict[int, dict] = {}
        for b in bot_starts:
            self.bots[b["id"]] = {
                "position": tuple(b["position"]),
                "inventory": [],
                "nav_target": None,  # (item_id, adj_pos)
                "intent": "idle",
            }

        self.spawn_pos = (width - 2, height - 2)
        self.stats = {"pickups": 0, "deliveries": 0, "waits": 0}
        self._last_intent: dict[int, tuple] = {}

        # Stuck detection state
        self._bot_history: dict[int, list[Pos]] = {}
        self._bot_stuck_counter: dict[int, int] = {}
        self._bot_skip_items: dict[int, dict[str, int]] = {}

    @classmethod
    def from_scout_log(cls, path: str) -> "FullGamePlanner":
        with open(path) as f:
            data = json.load(f)

        r0 = data["rounds"][0]
        grid = r0["grid"]
        width = grid["width"]
        height = grid["height"]
        walls = frozenset(tuple(w) for w in grid["walls"])

        shelf_items = data["all_items"]

        if r0.get("drop_off_zones"):
            drop_off_zones = [tuple(z) for z in r0["drop_off_zones"]]
        else:
            drop_off_zones = [tuple(r0["drop_off"])]

        order_sequence = [
            {"id": o["id"], "items_required": list(o["items_required"])}
            for o in data["all_orders_seen"]
        ]

        bot_starts = [
            {"id": b["id"], "position": tuple(b["position"])}
            for b in r0["bots"]
        ]

        max_rounds = data.get("total_rounds", r0.get("max_rounds", 300))

        return cls(
            width, height, walls, shelf_items, drop_off_zones,
            order_sequence, bot_starts, max_rounds,
        )

    # ================================================================
    # Main planning loop
    # ================================================================

    def plan(self, scout_path: str) -> dict[int, dict[int, str]]:
        """Generate full action plan covering all rounds.

        Phase 1: FK planning while known orders remain.
        Phase 2: Reactive greedy after FK orders exhausted.
        """
        # Each planning run should start with fresh anti-pheromone memory.
        reset_traffic_memory()

        from offline_sim import OfflineSim

        sim = OfflineSim.from_scout_log(scout_path)
        sim_bots: dict[int, dict] = {}
        for b in sim.bot_starts:
            sim_bots[b["id"]] = {"position": b["position"], "inventory": []}

        sim_active_idx = 0
        sim_orders_delivered: list[Counter] = [
            Counter() for _ in sim.order_sequence
        ]
        sorted_ids = sorted(sim_bots.keys())

        result: dict[int, dict[int, str]] = {}
        self._phase2_started = False
        self._phase2_round = self.max_rounds  # track when Phase 2 starts

        for rnd in range(self.max_rounds):
            # Sync planner state FROM sim (ground truth)
            for bid in sorted_ids:
                self.bots[bid]["position"] = tuple(sim_bots[bid]["position"])
                self.bots[bid]["inventory"] = list(sim_bots[bid]["inventory"])

            # Track history for stuck detection
            for bid in sorted_ids:
                hist = self._bot_history.setdefault(bid, [])
                hist.append(self.bots[bid]["position"])
                if len(hist) > 20:
                    hist.pop(0)

            if sim_active_idx >= len(self.order_sequence):
                # Phase 2: Reactive greedy for unknown future orders
                if not self._phase2_started:
                    self._phase2_started = True
                    self._phase2_round = rnd
                    # Reset nav targets for Phase 2 (different strategy)
                    for bot in self.bots.values():
                        bot["nav_target"] = None

                actions = self._plan_round_reactive(rnd)
            else:
                # Phase 1: FK planning
                actions = self._plan_round(rnd, sim_active_idx, sim_orders_delivered)

            result[rnd] = actions

            # Stuck detection (>=5 bots only)
            if self.num_bots >= 5:
                self._detect_stuck(rnd)

            # Execute in sim (Phase 2 actions won't score in offline_sim
            # because sim has no unknown orders, but we still execute to
            # track bot positions for consistency)
            for bid in sorted_ids:
                if sim_active_idx >= len(sim.order_sequence):
                    # Still execute movement actions so positions update
                    action_str = actions.get(bid, "wait")
                    if action_str.startswith("move_"):
                        sim._do_move(
                            sim_bots[bid], bid, action_str,
                            sim_bots, sorted_ids,
                        )
                    continue
                action_str = actions.get(bid, "wait")
                r = sim._resolve_action(
                    sim_bots[bid], bid, action_str, sim_bots, sorted_ids,
                    sim_active_idx, sim_orders_delivered,
                )
                if r.get("order_completed"):
                    sim_active_idx += r["order_completed"]
                    for bot in self.bots.values():
                        bot["nav_target"] = None

        return result

    # ================================================================
    # Round planning
    # ================================================================

    def _plan_round(
        self,
        rnd: int,
        active_idx: int,
        orders_delivered: list[Counter],
    ) -> dict[int, str]:
        """Plan one round with FK."""
        # Sort bots: delivering first (useful items), then picking, then idle
        # This ensures delivering bots claim routes first, matching PIBT priorities
        all_ids = sorted(self.bots.keys())
        if self.num_bots >= 5:
            deliver_ids = []
            other_ids = []
            for bid in all_ids:
                inv = self.bots[bid]["inventory"]
                has_useful = self._inv_has_active_items(inv, active_idx, orders_delivered)
                if inv and has_useful:
                    deliver_ids.append(bid)
                else:
                    other_ids.append(bid)
            sorted_ids = deliver_ids + other_ids
        else:
            sorted_ids = all_ids
        needs = self._compute_needs(active_idx, orders_delivered)
        if not needs:
            return {bid: "wait" for bid in sorted_ids}

        # Budget computation
        active_needed = dict(needs[0])
        preview_needed = dict(needs[1]) if len(needs) > 1 else {}

        # Foreknowledge: items needed in orders 2+ ahead
        future_needed: dict[str, int] = {}
        lookahead = 5 if self.num_bots == 1 else 8
        for i in range(2, min(len(needs), lookahead)):
            for t, c in needs[i].items():
                future_needed[t] = future_needed.get(t, 0) + c

        # Subtract items already in ALL bots' inventories
        for bid in sorted_ids:
            for item_type in self.bots[bid]["inventory"]:
                if active_needed.get(item_type, 0) > 0:
                    active_needed[item_type] -= 1
                elif preview_needed.get(item_type, 0) > 0:
                    preview_needed[item_type] -= 1
                elif future_needed.get(item_type, 0) > 0:
                    future_needed[item_type] -= 1

        # Drop-off load balancing (>=10 bots)
        drop_off_load: dict[Pos, int] = {}
        if self.num_bots >= 10:
            for dz in self.drop_off_zones:
                drop_off_load[tuple(dz)] = 0

        # Assign goals
        actions: dict[int, str] = {}
        goals: dict[int, Pos] = {}
        delivering_ids: set[int] = set()
        claimed_items: set[str] = set()
        prestage_count = 0
        max_prestage = max(self.num_bots // 4, 1)

        for bot_id in sorted_ids:
            result = self._assign_goal(
                bot_id, active_needed, preview_needed, future_needed,
                claimed_items, active_idx, orders_delivered,
                prestage_budget=max_prestage - prestage_count,
                drop_off_load=drop_off_load,
            )
            if len(result) >= 3 and result[2] == "prestage":
                prestage_count += 1

            self._last_intent[bot_id] = result
            if result[0] == "instant":
                actions[bot_id] = result[1]
            else:
                goals[bot_id] = result[1]
                if result[2] == "deliver":
                    delivering_ids.add(bot_id)
                    # Track drop-off zone load
                    if drop_off_load:
                        dz = result[1]
                        if dz in drop_off_load:
                            drop_off_load[dz] += 1

        # PIBT collision resolution
        self._resolve_movement(sorted_ids, goals, delivering_ids, actions)

        return actions

    # ================================================================
    # Goal assignment
    # ================================================================

    def _assign_goal(
        self,
        bot_id: int,
        active_needed: dict[str, int],
        preview_needed: dict[str, int],
        future_needed: dict[str, int],
        claimed_items: set[str],
        active_idx: int,
        orders_delivered: list[Counter],
        prestage_budget: int = 999,
        drop_off_load: dict[Pos, int] | None = None,
    ) -> tuple[str, ...]:
        """Assign goal to a bot. Returns ("instant", action) or ("move", pos, intent)."""
        bot = self.bots[bot_id]
        pos = bot["position"]
        inv = bot["inventory"]
        dz_set = set(tuple(dz) for dz in self.drop_off_zones)
        has_useful = self._inv_has_active_items(inv, active_idx, orders_delivered)

        # 1. At drop-off with useful items -> drop_off
        if inv and pos in dz_set and has_useful:
            bot["nav_target"] = None
            self.stats["deliveries"] += 1
            return ("instant", "drop_off")

        # 2. Adjacent pickup
        pickup = self._try_adjacent_pickup(
            bot_id, active_needed, preview_needed, future_needed, claimed_items,
        )
        if pickup:
            self.stats["pickups"] += 1
            return ("instant", pickup)

        # 3. Full with useful items -> deliver
        if len(inv) >= 3 and has_useful:
            bot["nav_target"] = None
            dz = self._balanced_drop_off(pos, drop_off_load)
            return ("move", dz, "deliver")

        # 4. Navigate to item (future items only via step 7 for multi-bot)
        if len(inv) < 3:
            step4_future = future_needed if self.num_bots == 1 else {}
            target = self._find_item_target(
                bot_id, active_needed, preview_needed, step4_future, claimed_items,
            )
            if target:
                return ("move", target, "pickup")

        # 5. Has useful items, nothing more to pick -> deliver
        if inv and has_useful:
            bot["nav_target"] = None
            dz = self._balanced_drop_off(pos, drop_off_load)
            return ("move", dz, "deliver")

        # 6. Full -> idle at spawn
        if len(inv) >= 3:
            return ("move", self.spawn_pos, "idle")

        # 7. Empty bot, nothing active to pick -> pick future items (>=5 bots, limited)
        if self.num_bots >= 5 and future_needed and prestage_budget > 0:
            target = self._find_item_target(
                bot_id, {}, {}, future_needed, claimed_items,
            )
            if target:
                return ("move", target, "prestage")

        # 8. Nothing to do -> idle near spawn
        self.stats["waits"] += 1
        return ("move", self.spawn_pos, "idle")

    # ================================================================
    # PIBT collision resolution
    # ================================================================

    def _resolve_movement(
        self,
        sorted_ids: list[int],
        goals: dict[int, Pos],
        delivering_ids: set[int],
        actions: dict[int, str],
    ) -> None:
        """PIBT collision resolution for moving bots."""
        if goals and self.num_bots > 1:
            pibt_agents = []
            spawn_bots = []
            PATH_DIRS = ((0, -1), (0, 1), (-1, 0), (1, 0))

            for bot_id, goal in goals.items():
                pos = self.bots[bot_id]["position"]
                if pos == self.spawn_pos:
                    spawn_bots.append((bot_id, goal))
                    continue

                desired = self.cache.next_step(pos, goal)
                if desired is None:
                    desired = pos

                # Build preference list with one-way aisle sorting
                prefs = [desired]
                alts = []
                for dx, dy in PATH_DIRS:
                    alt = (pos[0] + dx, pos[1] + dy)
                    if (alt != desired and alt not in self.blocked
                            and 0 <= alt[0] < self.width
                            and 0 <= alt[1] < self.height):
                        alts.append(alt)

                # One-way aisles: sort alts by traffic direction (<=20 bots)
                if alts and self.num_bots <= 20:
                    nearest_dz = self._nearest_drop_off(pos)
                    cur_d = self.cache.distance(pos, nearest_dz) or 999
                    nxt_d = self.cache.distance(desired, nearest_dz) or 999
                    if cur_d != nxt_d:
                        toward = nxt_d < cur_d
                        alts.sort(
                            key=lambda p: (-p[0], p[1]) if toward else (p[0], p[1])
                        )

                prefs.extend(alts)
                prefs.append(pos)  # stay put as last resort

                # Priority: delivering > picking > idle
                priority = 0.0
                if bot_id in delivering_ids:
                    dz_d = self.cache.distance(
                        pos, self._nearest_drop_off(pos)
                    ) or 50
                    priority = 1000.0 + max(0, 50 - dz_d)
                else:
                    last = self._last_intent.get(bot_id)
                    if last and len(last) >= 3 and last[2] == "pickup":
                        priority = 500.0
                    elif last and len(last) >= 3 and last[2] == "prestage":
                        priority = 300.0

                pibt_agents.append({
                    "id": bot_id,
                    "pos": pos,
                    "goal": goal,
                    "priority": priority,
                    "preference": prefs,
                })

            # Non-moving bot positions are blocked for PIBT
            non_moving_positions = frozenset(
                self.bots[bid]["position"] for bid in sorted_ids
                if bid not in goals
            )
            pibt_blocked = self.blocked | non_moving_positions

            # Resolve non-spawn bots with PIBT
            if pibt_agents:
                priority_by_role(pibt_agents, delivering_ids)
                resolved = resolve_pibt(
                    pibt_agents, pibt_blocked, self.width, self.height,
                )
                pibt_claimed: set[Pos] = set()
                for bot_id, next_pos in resolved.items():
                    pos = self.bots[bot_id]["position"]
                    pibt_claimed.add(next_pos)
                    if next_pos == pos:
                        actions[bot_id] = "wait"
                        self.stats["waits"] += 1
                    else:
                        actions[bot_id] = path_to_action(pos, next_pos)
            else:
                pibt_claimed = set()

            # Spawn bots: direct navigation, avoid claimed positions
            for bot_id, goal in spawn_bots:
                pos = self.bots[bot_id]["position"]
                next_pos = self.cache.next_step(pos, goal)
                if next_pos and next_pos not in pibt_claimed:
                    actions[bot_id] = path_to_action(pos, next_pos)
                    pibt_claimed.add(next_pos)
                else:
                    actions[bot_id] = "wait"
                    self.stats["waits"] += 1

        elif goals and self.num_bots == 1:
            for bot_id, goal in goals.items():
                pos = self.bots[bot_id]["position"]
                if pos == goal:
                    actions[bot_id] = "wait"
                    self.stats["waits"] += 1
                else:
                    next_pos = self.cache.next_step(pos, goal)
                    if next_pos:
                        actions[bot_id] = path_to_action(pos, next_pos)
                    else:
                        actions[bot_id] = "wait"
                        self.stats["waits"] += 1

        # Fill any missing bots
        for bid in sorted(self.bots.keys()):
            if bid not in actions:
                actions[bid] = "wait"
                self.stats["waits"] += 1

    # ================================================================
    # Stuck detection
    # ================================================================

    def _detect_stuck(self, rnd: int) -> None:
        """Layer 4 stuck detection (>=5 bots): 20 rounds, <=3 unique positions."""
        for bid in sorted(self.bots.keys()):
            hist = self._bot_history.get(bid, [])
            if len(hist) >= 20 and len(set(hist[-20:])) <= 3:
                c = self._bot_stuck_counter.get(bid, 0) + 1
                self._bot_stuck_counter[bid] = c
                if c >= 20:
                    nav = self.bots[bid].get("nav_target")
                    if nav:
                        item_id = nav[0]
                        skips = self._bot_skip_items.setdefault(bid, {})
                        skips[item_id] = rnd + 50
                    self.bots[bid]["nav_target"] = None
                    self._bot_stuck_counter[bid] = 0
            else:
                self._bot_stuck_counter[bid] = 0

            # Expire old skip entries
            skips = self._bot_skip_items.get(bid)
            if skips:
                expired = [k for k, v in skips.items() if v <= rnd]
                for k in expired:
                    del skips[k]

    # ================================================================
    # Phase 2: Reactive Greedy (after FK orders exhausted)
    # ================================================================

    def _plan_round_reactive(self, rnd: int) -> dict[int, str]:
        """Plan one round in reactive greedy mode (engine.py logic).

        Picks nearest items greedily, delivers when full or nothing to pick.
        Uses centralized dispatcher + load balancing for >=10 bots.
        """
        sorted_ids = sorted(self.bots.keys())
        actions: dict[int, str] = {}
        goals: dict[int, Pos] = {}
        delivering_ids: set[int] = set()
        claimed_items: set[str] = set()

        # Drop-off load balancing (>=10 bots): count delivering bots per zone
        drop_off_load: dict[Pos, int] = {}
        if self.num_bots >= 10:
            for dz in self.drop_off_zones:
                drop_off_load[tuple(dz)] = 0
            for bid in sorted_ids:
                bot = self.bots[bid]
                if bot["inventory"]:
                    best_dz = self._nearest_drop_off(bot["position"])
                    drop_off_load[best_dz] = drop_off_load.get(best_dz, 0) + 1

        # Centralized dispatcher for >=10 bots
        dispatch_targets: dict[int, tuple[str, Pos]] = {}
        if self.num_bots >= 10:
            dispatch_targets = self._dispatch_items_reactive(
                sorted_ids, claimed_items,
            )

        for bot_id in sorted_ids:
            bot = self.bots[bot_id]
            pos = bot["position"]
            inv = bot["inventory"]
            dz_set = set(tuple(dz) for dz in self.drop_off_zones)

            # 1. At drop-off with items -> drop_off
            if inv and pos in dz_set:
                actions[bot_id] = "drop_off"
                bot["nav_target"] = None
                continue

            # 2. Adjacent pickup (any item — no FK filter)
            pickup = self._try_adjacent_pickup_reactive(bot_id, claimed_items)
            if pickup:
                actions[bot_id] = pickup
                continue

            # 3. Full inventory -> deliver
            if len(inv) >= 3:
                bot["nav_target"] = None
                dz = self._nearest_drop_off_reactive(pos, drop_off_load)
                goals[bot_id] = dz
                delivering_ids.add(bot_id)
                continue

            # 4. Has items and nothing nearby to pick -> deliver
            # (Check if dispatcher assigned something first)
            if bot_id in dispatch_targets:
                item_id, target_pos = dispatch_targets[bot_id]
                bot["nav_target"] = (item_id, target_pos)
                goals[bot_id] = target_pos
                continue

            # 5. Navigate to nearest item (greedy)
            target = self._find_item_target_reactive(bot_id, claimed_items)
            if target:
                goals[bot_id] = target
                continue

            # 6. Has items, nothing to pick -> deliver
            if inv:
                bot["nav_target"] = None
                dz = self._nearest_drop_off_reactive(pos, drop_off_load)
                goals[bot_id] = dz
                delivering_ids.add(bot_id)
                continue

            # 7. Idle -> preposition near items
            idle_target = self._idle_preposition_reactive(bot_id, claimed_items)
            if idle_target:
                goals[bot_id] = idle_target
                continue

            # 8. Nothing to do
            actions[bot_id] = "wait"

        # PIBT collision resolution (shared with Phase 1)
        self._resolve_movement(sorted_ids, goals, delivering_ids, actions)

        return actions

    def _try_adjacent_pickup_reactive(
        self,
        bot_id: int,
        claimed_items: set[str],
    ) -> Optional[str]:
        """Pick up any adjacent item (no FK filter — reactive mode)."""
        bot = self.bots[bot_id]
        pos = bot["position"]
        if len(bot["inventory"]) >= 3:
            return None

        bot_skips = self._bot_skip_items.get(bot_id, {})
        best_item_id = None
        best_dist = float("inf")

        for item_id, item in self.item_by_id.items():
            if item_id in claimed_items or item_id in bot_skips:
                continue
            shelf_pos = tuple(item["position"])
            if abs(pos[0] - shelf_pos[0]) + abs(pos[1] - shelf_pos[1]) != 1:
                continue
            # Pick nearest drop-off item (for efficiency)
            dz = self._nearest_drop_off(pos)
            d = self.cache.distance(pos, dz) or 999
            if d < best_dist:
                best_dist = d
                best_item_id = item_id

        if best_item_id is not None:
            claimed_items.add(best_item_id)
            bot["nav_target"] = None
            return f"pick_up:{best_item_id}"
        return None

    def _find_item_target_reactive(
        self,
        bot_id: int,
        claimed_items: set[str],
    ) -> Optional[Pos]:
        """Find nearest item target (greedy, no FK filter)."""
        bot = self.bots[bot_id]
        pos = bot["position"]
        bot_skips = self._bot_skip_items.get(bot_id, {})

        # Check sticky nav target
        nav = bot["nav_target"]
        if nav:
            item_id, adj_pos = nav
            if (item_id in self.item_by_id
                    and item_id not in claimed_items
                    and item_id not in bot_skips
                    and pos != adj_pos):
                claimed_items.add(item_id)
                return adj_pos
            bot["nav_target"] = None

        candidates = []
        for item_id, item in self.item_by_id.items():
            if item_id in claimed_items or item_id in bot_skips:
                continue

            adj_cells = self._item_adj.get(item_id, [])
            if not adj_cells:
                continue

            best_adj = None
            best_d = float("inf")
            for adj in adj_cells:
                d = self.cache.distance(pos, adj)
                if d is not None and d < best_d:
                    best_d = d
                    best_adj = adj

            if best_adj is None:
                continue

            score = best_d

            # Congestion penalty (engine.py params: ±1x/±4y, *10)
            if self.num_bots >= 5:
                nearby = sum(
                    1 for bid, b in self.bots.items()
                    if bid != bot_id
                    and abs(b["position"][0] - best_adj[0]) <= 1
                    and abs(b["position"][1] - best_adj[1]) <= 4
                )
                score += nearby * 10

            candidates.append((score, item_id, best_adj))

        if not candidates:
            return None

        candidates.sort()
        _, best_id, best_adj = candidates[0]

        claimed_items.add(best_id)
        bot["nav_target"] = (best_id, best_adj)
        return best_adj

    def _dispatch_items_reactive(
        self,
        sorted_ids: list[int],
        claimed_items: set[str],
    ) -> dict[int, tuple[str, Pos]]:
        """Centralized ring-based dispatcher (engine.py logic for >=10 bots).

        Assigns items to bots using total_cost = dist(bot->item) + dist(item->drop_off).
        """
        available_bots = [
            bid for bid in sorted_ids
            if len(self.bots[bid]["inventory"]) < 3
        ]
        if not available_bots:
            return {}

        candidates = []
        used_items: set[str] = set(claimed_items)

        for item_id, item in self.item_by_id.items():
            if item_id in used_items:
                continue
            adj_cells = self._item_adj.get(item_id, [])
            for adj in adj_cells:
                drop_dist = None
                for dz in self.drop_off_zones:
                    d = self.cache.distance(adj, tuple(dz))
                    if d is not None and (drop_dist is None or d < drop_dist):
                        drop_dist = d
                if drop_dist is None:
                    continue
                for bid in available_bots:
                    bot_to_item = self.cache.distance(
                        self.bots[bid]["position"], adj,
                    )
                    if bot_to_item is None:
                        continue
                    total_cost = bot_to_item + drop_dist
                    candidates.append((total_cost, bid, item_id, adj))

        if not candidates:
            return {}

        candidates.sort(key=lambda x: (x[0], x[1], x[2]))

        result: dict[int, tuple[str, Pos]] = {}
        assigned_bots: set[int] = set()
        assigned_items: set[str] = set()

        for total_cost, bid, item_id, adj in candidates:
            if bid in assigned_bots or item_id in assigned_items:
                continue
            result[bid] = (item_id, adj)
            assigned_bots.add(bid)
            assigned_items.add(item_id)
            claimed_items.add(item_id)
            if len(assigned_bots) >= len(available_bots):
                break

        return result

    def _nearest_drop_off_reactive(
        self, pos: Pos, load: dict[Pos, int],
    ) -> Pos:
        """Nearest drop-off with load balancing (queue_count * 2 penalty)."""
        best = None
        best_score = float("inf")
        for dz in self.drop_off_zones:
            dz_t = tuple(dz)
            d = self.cache.distance(pos, dz_t)
            if d is None:
                continue
            score = d + load.get(dz_t, 0) * 2
            if score < best_score:
                best_score = score
                best = dz_t
        return best or tuple(self.drop_off_zones[0])

    def _idle_preposition_reactive(
        self, bot_id: int, claimed_items: set[str],
    ) -> Optional[Pos]:
        """Move idle bot toward nearest unclaimed item (engine.py idle logic)."""
        bot = self.bots[bot_id]
        pos = bot["position"]
        bot_skips = self._bot_skip_items.get(bot_id, {})

        best_target = None
        best_score = float("inf")
        best_item_id = None

        for item_id, item in self.item_by_id.items():
            if item_id in claimed_items or item_id in bot_skips:
                continue
            adj_cells = self._item_adj.get(item_id, [])
            for adj in adj_cells:
                d = self.cache.distance(pos, adj)
                if d is not None and d > 0:
                    score = d
                    if self.num_bots >= 5:
                        nearby = sum(
                            1 for bid, b in self.bots.items()
                            if bid != bot_id
                            and abs(b["position"][0] - adj[0]) <= 1
                            and abs(b["position"][1] - adj[1]) <= 4
                        )
                        score += nearby * 10
                    if score < best_score:
                        best_score = score
                        best_target = adj
                        best_item_id = item_id

        if best_target and best_item_id:
            claimed_items.add(best_item_id)
            bot["nav_target"] = (best_item_id, best_target)
            return best_target
        return None

    # ================================================================
    # Item selection and pickup (Phase 1 — FK mode)
    # ================================================================

    def _try_adjacent_pickup(
        self,
        bot_id: int,
        active_needed: dict[str, int],
        preview_needed: dict[str, int],
        future_needed: dict[str, int],
        claimed_items: set[str],
    ) -> Optional[str]:
        """Pick up adjacent needed item."""
        bot = self.bots[bot_id]
        pos = bot["position"]
        if len(bot["inventory"]) >= 3:
            return None

        own_nav = bot["nav_target"]
        own_item_id = own_nav[0] if own_nav else None
        bot_skips = self._bot_skip_items.get(bot_id, {})

        best_item_id = None
        best_priority = float("inf")

        for item_id, item in self.item_by_id.items():
            if item_id in claimed_items and item_id != own_item_id:
                continue
            if item_id in bot_skips:
                continue

            shelf_pos = tuple(item["position"])
            if abs(pos[0] - shelf_pos[0]) + abs(pos[1] - shelf_pos[1]) != 1:
                continue

            item_type = item["type"]

            if active_needed.get(item_type, 0) > 0:
                priority = 0
            elif preview_needed.get(item_type, 0) > 0:
                priority = 1
            elif future_needed.get(item_type, 0) > 0:
                priority = 2
            else:
                continue

            # Don't pick non-active items if active order still has unfulfilled items
            if priority > 0 and any(v > 0 for v in active_needed.values()):
                continue

            if priority < best_priority:
                best_priority = priority
                best_item_id = item_id

        if best_item_id is not None:
            item_type = self.item_by_id[best_item_id]["type"]
            claimed_items.add(best_item_id)
            bot["nav_target"] = None
            if active_needed.get(item_type, 0) > 0:
                active_needed[item_type] -= 1
            elif preview_needed.get(item_type, 0) > 0:
                preview_needed[item_type] -= 1
            elif future_needed.get(item_type, 0) > 0:
                future_needed[item_type] -= 1
            return f"pick_up:{best_item_id}"

        return None

    def _find_item_target(
        self,
        bot_id: int,
        active_needed: dict[str, int],
        preview_needed: dict[str, int],
        future_needed: dict[str, int],
        claimed_items: set[str],
    ) -> Optional[Pos]:
        """Find best item target position. Returns adjacent walkable cell."""
        bot = self.bots[bot_id]
        pos = bot["position"]
        bot_skips = self._bot_skip_items.get(bot_id, {})

        # Check sticky nav target
        nav = bot["nav_target"]
        if nav:
            item_id, adj_pos = nav
            if (item_id in self.item_by_id
                    and item_id not in claimed_items
                    and item_id not in bot_skips):
                item_type = self.item_by_id[item_id]["type"]
                needed = (
                    active_needed.get(item_type, 0) > 0
                    or preview_needed.get(item_type, 0) > 0
                    or future_needed.get(item_type, 0) > 0
                )
                if needed and pos != adj_pos:
                    claimed_items.add(item_id)
                    if active_needed.get(item_type, 0) > 0:
                        active_needed[item_type] -= 1
                    elif preview_needed.get(item_type, 0) > 0:
                        preview_needed[item_type] -= 1
                    elif future_needed.get(item_type, 0) > 0:
                        future_needed[item_type] -= 1
                    return adj_pos
            bot["nav_target"] = None

        # Find new target
        candidates = []
        has_active_unfulfilled = any(v > 0 for v in active_needed.values())

        for item_id, item in self.item_by_id.items():
            if item_id in claimed_items:
                continue
            if item_id in bot_skips:
                continue

            item_type = item["type"]

            if active_needed.get(item_type, 0) > 0:
                priority_score = 0
            elif preview_needed.get(item_type, 0) > 0:
                if has_active_unfulfilled and self.num_bots > 1:
                    continue
                priority_score = 20
            elif (not has_active_unfulfilled
                  and future_needed.get(item_type, 0) > 0):
                priority_score = 40
            else:
                continue

            adj_cells = self._item_adj.get(item_id, [])
            if not adj_cells:
                continue

            best_adj = None
            best_dist = float("inf")
            for adj in adj_cells:
                d = self.cache.distance(pos, adj)
                if d is not None and d < best_dist:
                    best_dist = d
                    best_adj = adj

            if best_adj is None:
                continue

            score = priority_score + best_dist

            # Congestion penalty (>=5 bots)
            if self.num_bots >= 5:
                nearby = sum(
                    1 for bid, b in self.bots.items()
                    if bid != bot_id
                    and abs(b["position"][0] - best_adj[0]) <= 1
                    and abs(b["position"][1] - best_adj[1]) <= 3
                )
                score += nearby * 8

            candidates.append((score, item_id, best_adj))

        if not candidates:
            return None

        candidates.sort()
        _, best_id, best_adj = candidates[0]

        item_type = self.item_by_id[best_id]["type"]
        claimed_items.add(best_id)
        bot["nav_target"] = (best_id, best_adj)
        if active_needed.get(item_type, 0) > 0:
            active_needed[item_type] -= 1
        elif preview_needed.get(item_type, 0) > 0:
            preview_needed[item_type] -= 1
        elif future_needed.get(item_type, 0) > 0:
            future_needed[item_type] -= 1

        return best_adj

    # ================================================================
    # Helpers
    # ================================================================

    def _inv_has_active_items(
        self, inv: list[str], active_idx: int, orders_delivered: list[Counter],
    ) -> bool:
        if active_idx >= len(self.order_sequence):
            return False
        order = self.order_sequence[active_idx]
        remaining = Counter(order["items_required"]) - orders_delivered[active_idx]
        for t in inv:
            if remaining.get(t, 0) > 0:
                return True
        return False

    def _balanced_drop_off(self, pos: Pos, load: dict[Pos, int] | None) -> Pos:
        """Drop-off zone with load balancing (>=10 bots) or nearest."""
        if not load:
            return self._nearest_drop_off(pos)
        best = None
        best_cost = float("inf")
        for dz in self.drop_off_zones:
            dz_t = tuple(dz)
            d = self.cache.distance(pos, dz_t)
            if d is None:
                continue
            cost = d + load.get(dz_t, 0) * 2
            if cost < best_cost:
                best_cost = cost
                best = dz_t
        return best or self._nearest_drop_off(pos)

    def _nearest_drop_off(self, pos: Pos) -> Pos:
        """Nearest drop-off zone by BFS distance."""
        best = None
        best_d = float("inf")
        for dz in self.drop_off_zones:
            dz_t = tuple(dz)
            d = self.cache.distance(pos, dz_t)
            if d is not None and d < best_d:
                best_d = d
                best = dz_t
        return best or tuple(self.drop_off_zones[0])

    def _compute_needs(
        self, active_idx: int, orders_delivered: list[Counter],
    ) -> list[Counter]:
        result = []
        for i in range(active_idx, len(self.order_sequence)):
            order = self.order_sequence[i]
            required = Counter(order["items_required"])
            delivered = orders_delivered[i]
            remaining = +(required - delivered)
            result.append(remaining)
        return result


# ================================================================
# Plan serialization
# ================================================================

def save_plan(
    plan: dict[int, dict[int, str]],
    map_name: str,
    total_rounds: int,
    output_path: str,
) -> None:
    action_map = {
        "move_up": "up", "move_down": "down",
        "move_left": "left", "move_right": "right",
        "drop_off": "drop_off", "wait": "wait",
    }

    plan_actions: dict[str, dict[str, str]] = {}
    for rnd, bot_actions in sorted(plan.items()):
        round_plan: dict[str, str] = {}
        for bot_id, action in sorted(bot_actions.items()):
            if action.startswith("pick_up:"):
                short = action
            else:
                short = action_map.get(action, action)
            round_plan[f"bot_{bot_id}"] = short
        plan_actions[str(rnd)] = round_plan

    out = {
        "map": map_name,
        "source": "full_game_planner",
        "total_rounds": total_rounds,
        "actions": plan_actions,
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(out, f)


# ================================================================
# CLI
# ================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Full-game planner: FK + PIBT for all rounds",
    )
    parser.add_argument("scout_log", help="Path to scout log JSON")
    parser.add_argument("-o", "--output", help="Output path")
    args = parser.parse_args()

    with open(args.scout_log) as f:
        data = json.load(f)

    map_name = data.get("map_name", "unknown")
    actual_score = data["game_over"]["score"]
    num_bots = len(data["rounds"][0]["bots"])
    num_orders = len(data["all_orders_seen"])

    print(f"Planning for {map_name} ({num_orders} orders, {num_bots} bots)")

    planner = FullGamePlanner.from_scout_log(args.scout_log)
    plan = planner.plan(args.scout_log)

    # Verify with offline sim
    from offline_sim import OfflineSim
    sim = OfflineSim.from_scout_log(args.scout_log)
    result = sim.run(plan)

    phase2_rnd = planner._phase2_round
    print(f"  Original score:  {actual_score}")
    print(f"  Planned score:   {result['score']} (offline sim — Phase 2 not scored)")
    print(f"  Items delivered: {result['items_delivered']}")
    print(f"  Orders done:     {result['orders_completed']}")
    print(f"  FK rounds:       {phase2_rnd} / {planner.max_rounds}")
    print(f"  Phase 2 rounds:  {planner.max_rounds - phase2_rnd}")
    print(f"  Stats:           {planner.stats}")

    improvement = result["score"] - actual_score
    if improvement > 0:
        pct = improvement / actual_score * 100 if actual_score else 0
        print(f"  Improvement:     +{improvement} ({pct:.1f}%)")
    elif improvement < 0:
        print(f"  REGRESSION:      {improvement}")
    else:
        print(f"  Same score")

    if args.output:
        out_path = args.output
    else:
        os.makedirs("plans", exist_ok=True)
        out_path = f"plans/{map_name}_full.json"

    save_plan(plan, map_name, planner.max_rounds, out_path)
    print(f"  Plan saved:      {out_path}")


if __name__ == "__main__":
    main()
