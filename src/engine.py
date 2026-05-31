"""Decision engine: takes GameState, returns actions for all bots."""

from __future__ import annotations

import logging
from typing import Optional

from state import GameState, Bot, Item, Order, Pos
from pathfinding import PathCache, find_adjacent_walkable, path_to_action, bfs
from pibt import resolve_pibt
from pibt_logger import PIBTLogger

logger = logging.getLogger("engine")


class Engine:
    """Multi-bot decision engine with greedy assignment and pre-picking."""

    def __init__(self) -> None:
        self._cache: Optional[PathCache] = None
        self._blocked: Optional[frozenset[Pos]] = None
        self._width: int = 0
        self._height: int = 0
        # Track last 4 positions per bot to detect oscillation
        self._bot_history: dict[int, list[Pos]] = {}
        # Sticky navigation targets: bot_id -> (item_id, adjacent_cell_pos)
        self._bot_nav_targets: dict[int, tuple[str, Pos]] = {}
        # Track active order to invalidate targets on order change
        self._last_active_order_id: Optional[str] = None
        # Oscillation redirect cooldown: bot_id -> round when target was last cleared
        self._oscillation_redirect_round: dict[int, int] = {}
        # Oscillation wait cooldown: bot_id -> round when bot last waited to break cycle
        self._oscillation_wait_round: dict[int, int] = {}
        # Current round number (set in decide(), used by _navigate_to)
        self._current_round: int = 0
        # Number of bots (set in decide(), used by _navigate_to)
        self._num_bots: int = 1
        # PIBT diagnostics (initialized lazily only when PIBT path is used)
        self._pibt_logger: PIBTLogger | None = None
        # Layer 4: long-term stuck detection (>=5 bots)
        self._bot_stuck_counter: dict[int, int] = {}
        # bot_id -> dict[item_id -> expiry_round]
        self._bot_skip_items: dict[int, dict[str, int]] = {}

    def _init_cache(self, state: GameState) -> None:
        """Build blocked set (walls + shelf positions) and path cache on first round."""
        shelf_positions = frozenset(item.position for item in state.items)
        self._blocked = state.walls | shelf_positions
        self._width = state.width
        self._height = state.height
        self._cache = PathCache(state.width, state.height, self._blocked)
        # Precompute distance maps for ALL drop-off zones
        self._drop_off_zones: tuple[Pos, ...] = state.drop_off_zones
        for zone in self._drop_off_zones:
            self._cache.get_distance_map(zone)

        logger.info(
            f"Cache initialized: {state.width}x{state.height}, "
            f"{len(state.walls)} walls, {len(shelf_positions)} shelves, "
            f"{len(state.bots)} bots, {len(self._drop_off_zones)} drop-off zones"
        )

    def decide(self, state: GameState) -> list[dict]:
        """Return list of action dicts for all bots."""
        if self._cache is None:
            self._init_cache(state)
        self._current_round = state.round
        self._num_bots = len(state.bots)

        active = state.active_order
        preview = state.preview_order

        # Invalidate sticky targets when active order changes
        active_id = active.id if active else None
        if active_id != self._last_active_order_id:
            self._bot_nav_targets.clear()
            self._last_active_order_id = active_id

        # Two views of what's needed:
        # 1. active_delivery: original order needs (for delivery/useful checks)
        # 2. active_pickup: what still needs to be fetched from shelves (minus inventories)
        active_delivery = dict(active.items_remaining) if active else {}
        preview_delivery = dict(preview.items_remaining) if preview else {}

        active_pickup = dict(active_delivery)
        preview_pickup = dict(preview_delivery)

        # Subtract items already in ALL bot inventories from pickup needs
        for b in state.bots:
            for item_type in b.inventory:
                if active_pickup.get(item_type, 0) > 0:
                    active_pickup[item_type] -= 1
                elif preview_pickup.get(item_type, 0) > 0:
                    preview_pickup[item_type] -= 1

        # Track which items are claimed by which bot this round
        claimed_items: set[str] = set()
        # Start occupied with ALL current bot positions
        occupied: set[Pos] = {b.position for b in state.bots}

        # Process bots in ID order (matches server resolution order)
        id_sorted_bots = sorted(state.bots, key=lambda b: b.id)

        # --- PRE-PASS: handle adjacent pickups BEFORE navigation claims ---
        # This prevents far-away bots from "claiming" items that a nearby bot
        # could pick up immediately (1 round vs N rounds of navigation).
        pre_actions: dict[int, dict] = {}
        if active:
            for bot in id_sorted_bots:
                if len(bot.inventory) >= 3:
                    continue
                # Don't pre-pick if bot should drop_off instead
                if self._is_drop_off(bot.position):
                    temp = dict(active_delivery)
                    has_useful = any(
                        temp.get(t, 0) > 0 for t in bot.inventory
                    )
                    if has_useful:
                        continue
                pickup = self._try_pickup(
                    bot, state, active_pickup, preview_pickup, claimed_items
                )
                if pickup:
                    pre_actions[bot.id] = pickup
                    self._bot_nav_targets.pop(bot.id, None)

        # --- MAIN PASS ---
        if self._num_bots >= 5:
            actions = self._decide_all_pibt(
                id_sorted_bots, state, active, preview,
                active_delivery, preview_delivery,
                active_pickup, preview_pickup,
                claimed_items, occupied, pre_actions,
            )
        else:
            actions = self._decide_all_sequential(
                id_sorted_bots, state, active, preview,
                active_delivery, preview_delivery,
                active_pickup, preview_pickup,
                claimed_items, occupied, pre_actions,
            )

        # --- Layer 4: long-term stuck detection (>=5 bots) ---
        if self._num_bots >= 5:
            for bot in id_sorted_bots:
                hist = self._bot_history.get(bot.id, [])
                if len(hist) >= 20 and len(set(hist[-20:])) <= 3:
                    c = self._bot_stuck_counter.get(bot.id, 0) + 1
                    self._bot_stuck_counter[bot.id] = c
                    if c >= 20:
                        # Genuinely stuck — abandon current target item
                        stuck_target = self._bot_nav_targets.pop(bot.id, None)
                        if stuck_target:
                            item_id = stuck_target[0]
                            skips = self._bot_skip_items.setdefault(bot.id, {})
                            skips[item_id] = state.round + 50
                        self._bot_stuck_counter[bot.id] = 0
                else:
                    self._bot_stuck_counter[bot.id] = 0
                # Expire old skip entries
                skips = self._bot_skip_items.get(bot.id)
                if skips:
                    expired = [k for k, v in skips.items() if v <= state.round]
                    for k in expired:
                        del skips[k]

        # --- Layer 4b: stuck detection for small maps (<5 bots) ---
        if self._num_bots < 5:
            for bot in id_sorted_bots:
                hist = self._bot_history.get(bot.id, [])
                stuck = False
                if len(hist) >= 10 and len(set(hist[-10:])) <= 2:
                    # Bot oscillating between 2 positions for 10+ rounds
                    stuck = True
                elif len(hist) >= 15 and len(set(hist[-15:])) <= 3:
                    # Bot stuck in 3-position cycle for 15+ rounds
                    stuck = True
                if stuck:
                    stuck_target = self._bot_nav_targets.pop(bot.id, None)
                    if stuck_target:
                        item_id = stuck_target[0]
                        skips = self._bot_skip_items.setdefault(bot.id, {})
                        skips[item_id] = state.round + 50
                # Expire old skip entries (same as >=5 block)
                skips = self._bot_skip_items.get(bot.id)
                if skips:
                    expired = [k for k, v in skips.items() if v <= state.round]
                    for k in expired:
                        del skips[k]

        return actions

    def get_pibt_report(self) -> dict | None:
        """Return PIBT diagnostics summary if PIBT has been active."""
        if self._pibt_logger is None:
            return None
        return self._pibt_logger.get_summary()

    def _decide_all_sequential(
        self,
        id_sorted_bots: list[Bot],
        state: GameState,
        active: Optional[Order],
        preview: Optional[Order],
        active_delivery: dict[str, int],
        preview_delivery: dict[str, int],
        active_pickup: dict[str, int],
        preview_pickup: dict[str, int],
        claimed_items: set[str],
        occupied: set[Pos],
        pre_actions: dict[int, dict],
    ) -> list[dict]:
        """Original sequential decision path (< 5 bots)."""
        actions: list[dict] = []
        for bot in id_sorted_bots:
            hist = self._bot_history.setdefault(bot.id, [])
            hist.append(bot.position)
            if len(hist) > 20:
                hist.pop(0)

            occupied.discard(bot.position)

            if bot.id in pre_actions:
                action = pre_actions[bot.id]
                occupied.add(bot.position)
            else:
                action = self._decide_bot(
                    bot, state, active, preview,
                    active_delivery, preview_delivery,
                    active_pickup, preview_pickup,
                    claimed_items, occupied, None,
                )
                if action["action"] in ("move_up", "move_down", "move_left", "move_right"):
                    from state import DIRS
                    dx, dy = DIRS[action["action"]]
                    next_pos = (bot.position[0] + dx, bot.position[1] + dy)
                    occupied.add(next_pos)
                else:
                    occupied.add(bot.position)

            actions.append(action)
        return actions

    def _decide_all_pibt(
        self,
        id_sorted_bots: list[Bot],
        state: GameState,
        active: Optional[Order],
        preview: Optional[Order],
        active_delivery: dict[str, int],
        preview_delivery: dict[str, int],
        active_pickup: dict[str, int],
        preview_pickup: dict[str, int],
        claimed_items: set[str],
        occupied: set[Pos],
        pre_actions: dict[int, dict],
    ) -> list[dict]:
        """PIBT-based decision path (>= 5 bots).

        Strategy: use existing _decide_bot (with empty occupied set) to get
        each bot's desired next step, then run PIBT to resolve conflicts.
        This preserves all existing navigation intelligence.
        """
        from state import DIRS

        bot_by_id = {b.id: b for b in state.bots}

        # --- Drop-off load balancing (>=10 bots) ---
        self._drop_off_load: dict[Pos, int] = {}
        if self._num_bots >= 10:
            for zone in self._drop_off_zones:
                self._drop_off_load[zone] = 0
            for b in state.bots:
                if self._bot_has_useful(b, active_delivery):
                    best_zone = self._drop_off_zones[0]
                    best_d = self._cache.distance(b.position, best_zone) or 999
                    for zone in self._drop_off_zones[1:]:
                        d = self._cache.distance(b.position, zone) or 999
                        if d < best_d:
                            best_d = d
                            best_zone = zone
                    self._drop_off_load[best_zone] += 1

        # --- Centralized dispatcher for >=10 bots ---
        dispatch_targets: dict[int, tuple[str, Pos]] = {}
        if self._num_bots >= 10 and active:
            dispatch_targets = self._dispatch_items(
                id_sorted_bots, state, active_pickup, preview_pickup,
                claimed_items, pre_actions,
            )

        # Phase A: get each bot's desired action
        raw_actions: dict[int, dict] = {}

        for bot in id_sorted_bots:
            hist = self._bot_history.setdefault(bot.id, [])
            hist.append(bot.position)
            if len(hist) > 20:
                hist.pop(0)

            if bot.id in pre_actions:
                raw_actions[bot.id] = pre_actions[bot.id]
                continue

            # If dispatcher assigned this bot to a specific item, navigate there
            if bot.id in dispatch_targets:
                item_id, target_pos = dispatch_targets[bot.id]
                if bot.position == target_pos:
                    # Already at target — let _decide_bot handle pickup
                    action = self._decide_bot(
                        bot, state, active, preview,
                        active_delivery, preview_delivery,
                        active_pickup, preview_pickup,
                        claimed_items, set(), None,
                    )
                else:
                    # Check if we should drop off first (on drop-off with useful)
                    has_useful = self._bot_has_useful(bot, active_delivery)
                    if has_useful and self._is_drop_off(bot.position):
                        action = {"bot": bot.id, "action": "drop_off"}
                    # Check if adjacent to a needed item — pickup first
                    elif len(bot.inventory) < 3:
                        pickup = self._try_pickup(
                            bot, state, active_pickup, preview_pickup, claimed_items
                        )
                        if pickup:
                            self._bot_nav_targets.pop(bot.id, None)
                            action = pickup
                        else:
                            self._bot_nav_targets[bot.id] = (item_id, target_pos)
                            nav = self._navigate_to(bot, target_pos, set(), None)
                            action = nav if nav else {"bot": bot.id, "action": "wait"}
                    else:
                        # Full inventory — go deliver
                        drop = self._nearest_drop_off(bot.position)
                        nav = self._navigate_to(bot, drop, set(), None)
                        action = nav if nav else {"bot": bot.id, "action": "wait"}
                raw_actions[bot.id] = action
                continue

            # Default: use existing _decide_bot logic
            action = self._decide_bot(
                bot, state, active, preview,
                active_delivery, preview_delivery,
                active_pickup, preview_pickup,
                claimed_items, set(), None,
            )
            raw_actions[bot.id] = action

        # Phase B: separate movers from non-movers
        from pathfinding import DIRECTIONS as PATH_DIRS
        move_actions = ("move_up", "move_down", "move_left", "move_right")
        pibt_agents: list[dict] = []
        non_movers: dict[int, dict] = {}
        desired_actions: dict[int, str] = {}
        resolved_actions: dict[int, str] = {}
        pibt_positions: dict[int, Pos] = {}

        for bot in id_sorted_bots:
            action = raw_actions[bot.id]
            if action["action"] in move_actions:
                dx, dy = DIRS[action["action"]]
                desired_next = (bot.position[0] + dx, bot.position[1] + dy)
                desired_actions[bot.id] = action["action"]
                pibt_positions[bot.id] = bot.position
                # Use desired_next as the "goal" for PIBT
                real_bot = bot_by_id[bot.id]
                has_useful = self._bot_has_useful(real_bot, active_delivery)
                if has_useful:
                    # Delivering bots: closer to drop-off = higher priority
                    drop_d = self._cache.distance(bot.position, self._nearest_drop_off(bot.position)) or 50
                    priority = 1000.0 + max(0, 50 - drop_d)
                elif bot.id in dispatch_targets:
                    # Dispatched bots going to assigned item
                    priority = 750.0
                else:
                    priority = 500.0

                # Build preference list: desired step first, then alternatives
                prefs = [desired_next]
                alts: list[Pos] = []
                for ddx, ddy in PATH_DIRS:
                    alt = (bot.position[0] + ddx, bot.position[1] + ddy)
                    if alt != desired_next and alt not in self._blocked:
                        if 0 <= alt[0] < self._width and 0 <= alt[1] < self._height:
                            alts.append(alt)
                # One-way aisle: reorder by traffic direction (<=20 bots)
                if self._num_bots <= 20 and alts:
                    nearest_drop = self._nearest_drop_off(bot.position)
                    cur_ddist = self._cache.distance(bot.position, nearest_drop) or 999
                    nxt_ddist = self._cache.distance(desired_next, nearest_drop) or 999
                    if cur_ddist != nxt_ddist:
                        toward = nxt_ddist < cur_ddist
                        alts.sort(key=lambda p: (-p[0], p[1]) if toward else (p[0], p[1]))
                prefs.extend(alts)
                prefs.append(bot.position)  # stay put as last resort

                pibt_agents.append({
                    "id": bot.id,
                    "pos": bot.position,
                    "goal": desired_next,
                    "priority": priority,
                    "preference": prefs,
                })
            else:
                non_movers[bot.id] = action

        # Non-moving bot positions are blocked for PIBT
        non_moving_positions = frozenset(
            bot_by_id[bid].position for bid in non_movers
        )
        pibt_blocked = self._blocked | non_moving_positions

        if pibt_agents:
            pibt_result = resolve_pibt(pibt_agents, pibt_blocked, self._width, self._height)
        else:
            pibt_result = {}

        # Phase C: convert to actions
        actions: list[dict] = []
        for bot in id_sorted_bots:
            if bot.id in non_movers:
                actions.append(non_movers[bot.id])
            elif bot.id in pibt_result:
                next_pos = pibt_result[bot.id]
                if next_pos == bot.position:
                    resolved_actions[bot.id] = "wait"
                    actions.append({"bot": bot.id, "action": "wait"})
                else:
                    action_str = path_to_action(bot.position, next_pos)
                    resolved_actions[bot.id] = action_str
                    actions.append({"bot": bot.id, "action": action_str})
            else:
                if bot.id in desired_actions:
                    resolved_actions[bot.id] = "wait"
                actions.append({"bot": bot.id, "action": "wait"})

        if desired_actions:
            if self._pibt_logger is None:
                self._pibt_logger = PIBTLogger()
            self._pibt_logger.log_round(
                round_num=self._current_round,
                desired=desired_actions,
                resolved=resolved_actions,
                bot_positions=pibt_positions,
            )

        return actions

    def _dispatch_items(
        self,
        id_sorted_bots: list[Bot],
        state: GameState,
        active_pickup: dict[str, int],
        preview_pickup: dict[str, int],
        claimed_items: set[str],
        pre_actions: dict[int, dict],
    ) -> dict[int, tuple[str, Pos]]:
        """Centralized ring-based dispatcher.

        Ring 1 (closest to drop-off): assigned to ACTIVE order items
        Ring 2 (medium distance): assigned to PREVIEW order items (pre-loading)
        Ring 3+ (far): left for default _decide_bot (idle preposition)

        Each ring uses total_cost = dist(bot->item) + dist(item->drop_off)
        to greedily assign lowest-cost (bot, item) pairs.
        """
        available_bots = [
            b for b in id_sorted_bots
            if b.id not in pre_actions and len(b.inventory) < 3
        ]
        if not available_bots:
            return {}

        assignments: dict[int, tuple[str, Pos]] = {}
        assigned_bots: set[int] = set()
        used_items: set[str] = set(claimed_items)

        # --- Ring 1: Active order items ---
        active_needed = {k: v for k, v in active_pickup.items() if v > 0}
        if active_needed:
            ring1 = self._assign_ring(
                available_bots, state, active_needed, used_items, assigned_bots,
            )
            for bot_id, (item_id, adj) in ring1.items():
                assignments[bot_id] = (item_id, adj)
                assigned_bots.add(bot_id)
                used_items.add(item_id)
                claimed_items.add(item_id)

        # Ring 2 (preview pre-loading) disabled — hurt score in testing

        return assignments

    def _assign_ring(
        self,
        bots: list[Bot],
        state: GameState,
        needed_counts: dict[str, int],
        used_items: set[str],
        assigned_bots: set[int],
    ) -> dict[int, tuple[str, Pos]]:
        """Assign items to bots for one ring using total round-trip cost."""
        candidates = []
        for item in state.items:
            if item.id in used_items:
                continue
            if needed_counts.get(item.type, 0) <= 0:
                continue
            adj_cells = find_adjacent_walkable(
                item.position, self._blocked, self._width, self._height
            )
            for adj in adj_cells:
                drop_dist = None
                for zone in self._drop_off_zones:
                    d = self._cache.distance(adj, zone)
                    if d is not None and (drop_dist is None or d < drop_dist):
                        drop_dist = d
                if drop_dist is None:
                    continue
                for bot in bots:
                    if bot.id in assigned_bots:
                        continue
                    bot_to_item = self._cache.distance(bot.position, adj)
                    if bot_to_item is None:
                        continue
                    total_cost = bot_to_item + drop_dist
                    candidates.append((total_cost, bot.id, item.id, item.type, adj))

        if not candidates:
            return {}

        candidates.sort(key=lambda x: (x[0], x[1], x[2]))

        result: dict[int, tuple[str, Pos]] = {}
        local_assigned: set[int] = set()
        local_items: set[str] = set()
        remaining = dict(needed_counts)

        for total_cost, bot_id, item_id, item_type, adj in candidates:
            if bot_id in local_assigned or bot_id in assigned_bots:
                continue
            if item_id in local_items or item_id in used_items:
                continue
            if remaining.get(item_type, 0) <= 0:
                continue

            result[bot_id] = (item_id, adj)
            local_assigned.add(bot_id)
            local_items.add(item_id)
            remaining[item_type] -= 1

            if all(v <= 0 for v in remaining.values()):
                break

        return result

    def _decide_bot(
        self,
        bot: Bot,
        state: GameState,
        active: Optional[Order],
        preview: Optional[Order],
        active_delivery: dict[str, int],
        preview_delivery: dict[str, int],
        active_pickup: dict[str, int],
        preview_pickup: dict[str, int],
        claimed_items: set[str],
        occupied: set[Pos],
        current_positions: set[Pos],
        navigate_active: bool = True,
    ) -> dict:
        if not active:
            return {"bot": bot.id, "action": "wait"}

        # Check useful items using DELIVERY needs (original order requirements)
        useful_count = 0
        temp_needed = dict(active_delivery)
        for item_type in bot.inventory:
            if temp_needed.get(item_type, 0) > 0:
                useful_count += 1
                temp_needed[item_type] -= 1
        has_useful = useful_count > 0

        # How many items still need to be picked from shelves
        remaining_to_pick = sum(max(0, v) for v in active_pickup.values())

        # --- DROPOFF: if carrying useful items and ON any drop_off ---
        if has_useful and self._is_drop_off(bot.position):
            return {"bot": bot.id, "action": "drop_off"}

        # --- PICKUP: if adjacent to a needed item (always try before delivering) ---
        if len(bot.inventory) < 3:
            pickup_action = self._try_pickup(
                bot, state, active_pickup, preview_pickup, claimed_items
            )
            if pickup_action:
                self._bot_nav_targets.pop(bot.id, None)
                return pickup_action

        # --- NAVIGATE TO DROPOFF: deliver when inventory full or nothing left to pick ---
        if has_useful:
            drop_target = self._nearest_drop_off(bot.position)
            if len(bot.inventory) >= 3:
                my_dist = self._cache.distance(bot.position, drop_target)
                if my_dist == 1 and drop_target in occupied:
                    return {"bot": bot.id, "action": "wait"}
                return self._navigate_to(bot, drop_target, occupied, current_positions)
            if remaining_to_pick <= 0:
                if preview_pickup and len(bot.inventory) < 3:
                    pickup_preview = self._try_pickup_preview_enroute(
                        bot, state, preview_pickup, claimed_items
                    )
                    if pickup_preview:
                        return pickup_preview
                my_dist = self._cache.distance(bot.position, drop_target)
                if my_dist == 1 and drop_target in occupied:
                    return {"bot": bot.id, "action": "wait"}
                return self._navigate_to(bot, drop_target, occupied, current_positions)

        # --- NAVIGATE TO NEAREST NEEDED ITEM (active first, then preview) ---
        nav_active_pickup = active_pickup if navigate_active else {}
        nav_remaining = sum(max(0, v) for v in nav_active_pickup.values())
        preview_remaining = sum(max(0, v) for v in preview_pickup.values())
        if len(bot.inventory) < 3 and (nav_remaining > 0 or preview_remaining > 0):
            nav_action = self._navigate_to_item(
                bot, state, nav_active_pickup, preview_pickup, claimed_items, occupied,
                current_positions,
            )
            if nav_action:
                return nav_action

        # --- If carrying useful items but still gathering, go deliver ---
        if has_useful:
            drop_target = self._nearest_drop_off(bot.position)
            my_dist = self._cache.distance(bot.position, drop_target)
            if my_dist == 1 and drop_target in occupied:
                return {"bot": bot.id, "action": "wait"}
            return self._navigate_to(bot, drop_target, occupied, current_positions)

        # --- CLEAR DROP_OFF AREA: idle bots must not block deliveries ---
        nearest_drop = self._nearest_drop_off(bot.position)
        dist_to_drop = self._cache.distance(bot.position, nearest_drop)
        if not has_useful and dist_to_drop is not None and dist_to_drop <= 2:
            # Check if any bot has useful items that need delivering
            any_delivering = any(
                self._bot_has_useful(b, active_delivery) and b.id != bot.id
                for b in state.bots
            )
            if any_delivering:
                # Move away from drop_off
                from pathfinding import DIRECTIONS
                best_retreat = None
                best_dist = -1
                for dx, dy in DIRECTIONS:
                    nx, ny = bot.position[0] + dx, bot.position[1] + dy
                    r = (nx, ny)
                    if (0 <= nx < self._width and 0 <= ny < self._height
                            and r not in self._blocked and r not in occupied):
                        r_dist = self._cache.distance(r, nearest_drop)
                        if r_dist is not None and r_dist > best_dist:
                            best_dist = r_dist
                            best_retreat = r
                if best_retreat:
                    action_str = path_to_action(bot.position, best_retreat)
                    return {"bot": bot.id, "action": action_str}

        # --- GET OFF drop_off if blocking ---
        if self._is_drop_off(bot.position) and not has_useful:
            from pathfinding import DIRECTIONS
            for dx, dy in DIRECTIONS:
                nx, ny = bot.position[0] + dx, bot.position[1] + dy
                adj = (nx, ny)
                if (0 <= nx < self._width and 0 <= ny < self._height
                        and adj not in self._blocked and adj not in occupied):
                    action_str = path_to_action(bot.position, adj)
                    return {"bot": bot.id, "action": action_str}

        # --- IDLE: pre-position near unclaimed items ---
        idle_action = self._idle_preposition(bot, state, claimed_items, occupied, current_positions)
        if idle_action:
            return idle_action

        return {"bot": bot.id, "action": "wait"}

    @staticmethod
    def _bot_has_useful(bot: Bot, active_delivery: dict[str, int]) -> bool:
        """Check if bot has any items useful for the active order."""
        temp = dict(active_delivery)
        for item_type in bot.inventory:
            if temp.get(item_type, 0) > 0:
                temp[item_type] -= 1
                return True
        return False

    def _nearest_needed_item_dist(
        self,
        bot: Bot,
        state: GameState,
        active_pickup: dict[str, int],
        preview_pickup: dict[str, int],
        claimed_items: set[str],
    ) -> int | None:
        """Return distance to the nearest unclaimed needed item (active or preview)."""
        best = None
        for item in state.items:
            if item.id in claimed_items:
                continue
            if active_pickup.get(item.type, 0) <= 0 and preview_pickup.get(item.type, 0) <= 0:
                continue
            adj_cells = find_adjacent_walkable(
                item.position, self._blocked, self._width, self._height
            )
            for adj in adj_cells:
                d = self._cache.distance(bot.position, adj)
                if d is not None and (best is None or d < best):
                    best = d
        return best

    def _nearest_drop_off(self, pos: Pos) -> Pos:
        """Return the drop-off zone closest to the given position.

        For >=10 bots, applies load balancing: penalizes drop-off zones
        where many delivering bots are already heading.
        """
        load = getattr(self, '_drop_off_load', {})
        best = self._drop_off_zones[0]
        best_score = float('inf')
        for zone in self._drop_off_zones:
            d = self._cache.distance(pos, zone)
            if d is None:
                continue
            score = d + load.get(zone, 0) * 2
            if score < best_score:
                best_score = score
                best = zone
        return best

    def _is_drop_off(self, pos: Pos) -> bool:
        """Check if position is any drop-off zone."""
        return pos in self._drop_off_zones

    def _idle_preposition(
        self,
        bot: Bot,
        state: GameState,
        claimed_items: set[str],
        occupied: set[Pos],
        current_positions: set[Pos] | None = None,
    ) -> Optional[dict]:
        """Move idle bot toward nearest unclaimed item to pre-position for future orders."""
        # On crowded maps, oscillating idle bots should redirect to a different target
        if len(state.bots) >= 5:
            hist = self._bot_history.get(bot.id, [])
            if len(hist) >= 6:
                unique = set(hist[-6:])
                if 2 <= len(unique) <= 3:
                    # Actually oscillating — clear sticky target to force different aisle
                    self._bot_nav_targets.pop(bot.id, None)
                    # Fall through to pick new target with congestion penalty

        # Check sticky target first (only for ≤5 bots)
        if len(state.bots) <= 5 and bot.id in self._bot_nav_targets:
            sticky_item_id, sticky_pos = self._bot_nav_targets[bot.id]
            sticky_item = next((i for i in state.items if i.id == sticky_item_id), None)
            if (sticky_item
                    and sticky_item.id not in claimed_items
                    and bot.position != sticky_pos):
                claimed_items.add(sticky_item.id)
                return self._navigate_to(bot, sticky_pos, occupied, current_positions)
            self._bot_nav_targets.pop(bot.id, None)

        best_target: Optional[Pos] = None
        best_dist = float("inf")
        best_item_id: Optional[str] = None

        num_bots = len(state.bots)
        idle_skips = self._bot_skip_items.get(bot.id, {})
        for item in state.items:
            if item.id in claimed_items:
                continue
            if item.id in idle_skips:
                continue
            adj_cells = find_adjacent_walkable(
                item.position, self._blocked, self._width, self._height
            )
            for adj in adj_cells:
                dist = self._cache.distance(bot.position, adj)
                if dist is not None and dist > 0:
                    idle_score = dist
                    if num_bots >= 5:
                        nearby = sum(
                            1 for b in state.bots
                            if b.id != bot.id
                            and abs(b.position[0] - adj[0]) <= 1
                            and abs(b.position[1] - adj[1]) <= 4
                        )
                        idle_score += nearby * 10
                    if idle_score < best_dist:
                        best_dist = idle_score
                        best_target = adj
                        best_item_id = item.id

        if best_target and best_item_id:
            claimed_items.add(best_item_id)
            self._bot_nav_targets[bot.id] = (best_item_id, best_target)
            return self._navigate_to(bot, best_target, occupied, current_positions)
        return None

    def _try_pickup(
        self,
        bot: Bot,
        state: GameState,
        active_needed: dict[str, int],
        preview_needed: dict[str, int],
        claimed_items: set[str],
    ) -> Optional[dict]:
        """If bot is adjacent to a needed item, pick it up."""
        if len(bot.inventory) >= 3:
            return None

        bx, by = bot.position
        best_item: Optional[Item] = None
        best_priority = 999

        for item in state.items:
            if item.id in claimed_items:
                continue
            ix, iy = item.position
            if abs(bx - ix) + abs(by - iy) != 1:
                continue

            # Priority: active order items first, then preview
            if active_needed.get(item.type, 0) > 0:
                priority = 0
            elif preview_needed.get(item.type, 0) > 0:
                priority = 1
            else:
                continue  # don't pick useless items

            if priority < best_priority or (priority == best_priority and best_item is not None and item.id < best_item.id):
                best_priority = priority
                best_item = item

        if best_item:
            # Don't pick up preview items on crowded maps — they become dead weight
            # when the current order completes before delivery
            if best_priority == 1:
                remaining_active = sum(max(0, v) for v in active_needed.values())
                if len(state.bots) <= 2:
                    if remaining_active > 0:
                        return None
                elif self._num_bots >= 10:
                    if remaining_active > 0:
                        return None  # Skip preview when active items still needed

            claimed_items.add(best_item.id)
            if best_priority == 0:
                active_needed[best_item.type] = active_needed.get(best_item.type, 0) - 1
            else:
                preview_needed[best_item.type] = preview_needed.get(best_item.type, 0) - 1
            return {"bot": bot.id, "action": "pick_up", "item_id": best_item.id}

        return None

    def _navigate_to_item(
        self,
        bot: Bot,
        state: GameState,
        active_needed: dict[str, int],
        preview_needed: dict[str, int],
        claimed_items: set[str],
        occupied: set[Pos],
        current_positions: set[Pos] | None = None,
    ) -> Optional[dict]:
        """Find nearest needed item and navigate to an adjacent walkable cell.

        Uses sticky targeting: if bot already has a valid target from last round,
        keep pursuing it to prevent oscillation from round-to-round target switching.

        Uses weighted scoring: preview items get a distance penalty so active
        items are preferred when roughly equidistant, but far-away active items
        won't block a nearby preview pickup on multi-bot maps.
        """
        # --- Break oscillation: switch to alternate adjacent cell of same item ---
        num_bots = len(state.bots)
        if bot.id in self._bot_nav_targets:
            hist = self._bot_history.get(bot.id, [])
            if len(hist) >= 4 and len(set(hist[-4:])) <= 2:
                last_redirect = self._oscillation_redirect_round.get(bot.id, -99)
                if state.round - last_redirect >= 5:
                    self._oscillation_redirect_round[bot.id] = state.round
                    sticky_item_id, sticky_pos = self._bot_nav_targets[bot.id]
                    sticky_item = next(
                        (i for i in state.items if i.id == sticky_item_id), None
                    )
                    if sticky_item:
                        adj_cells = find_adjacent_walkable(
                            sticky_item.position, self._blocked,
                            self._width, self._height,
                        )
                        alt_cells = [c for c in adj_cells if c != sticky_pos]
                        if alt_cells:
                            alt_cells.sort(
                                key=lambda c: (self._cache.distance(
                                    bot.position, c
                                ) or 999, c)
                            )
                            self._bot_nav_targets[bot.id] = (
                                sticky_item_id, alt_cells[0]
                            )

        # --- Sticky target check: reuse previous target if still valid ---
        if num_bots <= 5 and bot.id in self._bot_nav_targets:
            sticky_item_id, sticky_pos = self._bot_nav_targets[bot.id]
            sticky_item = next((i for i in state.items if i.id == sticky_item_id), None)
            if (sticky_item
                    and sticky_item.id not in claimed_items
                    and bot.position != sticky_pos):
                is_active = active_needed.get(sticky_item.type, 0) > 0
                is_preview = preview_needed.get(sticky_item.type, 0) > 0
                if is_active or is_preview:
                    claimed_items.add(sticky_item.id)
                    if is_active:
                        active_needed[sticky_item.type] -= 1
                    else:
                        preview_needed[sticky_item.type] -= 1
                    return self._navigate_to(bot, sticky_pos, occupied, current_positions)
            # Sticky target invalid — clear it
            del self._bot_nav_targets[bot.id]

        # --- Normal search ---
        preview_penalty = 50 if num_bots <= 2 else max(5, 20 - num_bots * 2)
        # >= 10 bots: skip preview when active items still available
        remaining_active = sum(max(0, v) for v in active_needed.values())
        skip_preview = (self._num_bots >= 10 and remaining_active > 0)

        bot_skips = self._bot_skip_items.get(bot.id, {})
        best_item: Optional[Item] = None
        best_target: Optional[Pos] = None
        best_score = float("inf")
        best_is_active = False
        for item in state.items:
            if item.id in claimed_items:
                continue
            if item.id in bot_skips:
                continue

            if active_needed.get(item.type, 0) > 0:
                penalty = 0
                is_active = True
            elif preview_needed.get(item.type, 0) > 0:
                if skip_preview:
                    continue
                penalty = preview_penalty
                is_active = False
            else:
                continue

            adj_cells = find_adjacent_walkable(
                item.position, self._blocked, self._width, self._height
            )
            for adj in adj_cells:
                dist = self._cache.distance(bot.position, adj)
                if dist is not None:
                    score = dist + penalty
                    # Congestion avoidance: penalize targets near other bots
                    if num_bots >= 5:
                        nearby = sum(
                            1 for b in state.bots
                            if b.id != bot.id
                            and abs(b.position[0] - adj[0]) <= 1
                            and abs(b.position[1] - adj[1]) <= 4
                        )
                        score += nearby * 10
                    if score < best_score or (score == best_score and best_item is not None and (item.id, adj) < (best_item.id, best_target)):
                        best_score = score
                        best_item = item
                        best_target = adj
                        best_is_active = is_active

        # Fallback: if skip set blocked all items, clear it and retry won't help this round
        if best_item and best_target:
            claimed_items.add(best_item.id)
            if best_is_active:
                active_needed[best_item.type] = active_needed.get(best_item.type, 0) - 1
            else:
                preview_needed[best_item.type] = preview_needed.get(best_item.type, 0) - 1
            # Save sticky target
            self._bot_nav_targets[bot.id] = (best_item.id, best_target)
            return self._navigate_to(bot, best_target, occupied, current_positions)

        if bot_skips:
            self._bot_skip_items.pop(bot.id, None)

        return None

    def _try_pickup_preview_enroute(
        self,
        bot: Bot,
        state: GameState,
        preview_needed: dict[str, int],
        claimed_items: set[str],
    ) -> Optional[dict]:
        """Pick up a preview item if bot is adjacent to one (while heading to drop-off)."""
        bx, by = bot.position
        for item in state.items:
            if item.id in claimed_items:
                continue
            if preview_needed.get(item.type, 0) <= 0:
                continue
            ix, iy = item.position
            if abs(bx - ix) + abs(by - iy) == 1:
                claimed_items.add(item.id)
                preview_needed[item.type] -= 1
                return {"bot": bot.id, "action": "pick_up", "item_id": item.id}
        return None

    def _navigate_to(
        self, bot: Bot, target: Pos, occupied: set[Pos],
        current_positions: set[Pos] | None = None,
    ) -> dict:
        """Navigate bot one step toward target, avoiding planned-occupied cells."""
        if bot.position == target:
            return {"bot": bot.id, "action": "wait"}

        # Detect oscillation: if bot has been cycling between 2 positions
        hist = self._bot_history.get(bot.id, [])
        recently_visited: frozenset[Pos] = frozenset()
        if len(hist) >= 4:
            unique_recent = set(hist[-4:])
            if len(unique_recent) <= 2:
                # Oscillation detected — escape to a cell outside the cycle
                last_escape = self._oscillation_wait_round.get(bot.id, -99)
                if self._current_round - last_escape >= 4:
                    from pathfinding import DIRECTIONS
                    escapes = []
                    for dx, dy in DIRECTIONS:
                        nx, ny = bot.position[0] + dx, bot.position[1] + dy
                        esc = (nx, ny)
                        if (0 <= nx < self._width
                                and 0 <= ny < self._height
                                and esc not in self._blocked
                                and esc not in occupied
                                and esc not in unique_recent):
                            dist = self._cache.distance(esc, target)
                            if dist is not None:
                                escapes.append((dist, esc))
                    if escapes:
                        escapes.sort()
                        self._oscillation_wait_round[bot.id] = self._current_round
                        self._bot_history[bot.id] = [bot.position]
                        action_str = path_to_action(bot.position, escapes[0][1])
                        return {"bot": bot.id, "action": action_str}
                # Fallback: avoid recent positions in BFS
                recently_visited = frozenset(unique_recent - {bot.position})

        # Always plan full path avoiding occupied cells to prevent oscillation
        extra_blocked = self._blocked | frozenset(occupied) | recently_visited
        path = bfs(bot.position, target, extra_blocked, self._width, self._height)

        if path:
            action_str = path_to_action(bot.position, path[0])
            return {"bot": bot.id, "action": action_str}

        # Retry without oscillation avoidance if it blocked all paths
        if recently_visited:
            extra_blocked2 = self._blocked | frozenset(occupied)
            path2 = bfs(bot.position, target, extra_blocked2, self._width, self._height)
            if path2:
                action_str = path_to_action(bot.position, path2[0])
                return {"bot": bot.id, "action": action_str}

        # Target itself may be occupied — try standard path ignoring occupied
        std_path = self._cache.get_path(bot.position, target)
        if not std_path:
            return {"bot": bot.id, "action": "wait"}

        next_pos = std_path[0]
        if next_pos not in occupied:
            action_str = path_to_action(bot.position, next_pos)
            return {"bot": bot.id, "action": action_str}

        # Deadlock breaker: if adjacent to target but target occupied,
        # retreat to give the blocking bot room to move off
        bx, by = bot.position
        tx, ty = target
        if abs(bx - tx) + abs(by - ty) == 1:
            from pathfinding import DIRECTIONS
            for dx, dy in DIRECTIONS:
                retreat = (bx + dx, by + dy)
                if (retreat != target
                        and 0 <= retreat[0] < self._width
                        and 0 <= retreat[1] < self._height
                        and retreat not in self._blocked
                        and retreat not in occupied):
                    action_str = path_to_action(bot.position, retreat)
                    return {"bot": bot.id, "action": action_str}

        return {"bot": bot.id, "action": "wait"}
