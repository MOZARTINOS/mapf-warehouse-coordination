"""Standalone PIBT (Priority Inheritance with Backtracking) module."""

from __future__ import annotations

from typing import Callable

from state import Pos

DIRECTIONS: tuple[Pos, ...] = ((0, -1), (0, 1), (-1, 0), (1, 0))

# Anti-pheromone traffic memory (module-level by design).
MULTI_BOT_ANTI_THRESHOLD = 5
EDGE_DECAY = 0.97
EDGE_ADD = 0.75
EDGE_PRUNE = 0.05
EDGE_HEAT_WEIGHT = 0.18
STAY_BIAS = 0.0
_EDGE_HEAT: dict[tuple[Pos, Pos], float] = {}


def _neighbors(pos: Pos, blocked: frozenset[Pos], width: int, height: int) -> list[Pos]:
    """Return walkable adjacent cells."""
    x, y = pos
    out: list[Pos] = []
    for dx, dy in DIRECTIONS:
        nx, ny = x + dx, y + dy
        nxt = (nx, ny)
        if 0 <= nx < width and 0 <= ny < height and nxt not in blocked:
            out.append(nxt)
    return out


def _manhattan(a: Pos, b: Pos) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _norm_edge(a: Pos, b: Pos) -> tuple[Pos, Pos]:
    """Canonical undirected edge key."""
    return (a, b) if a <= b else (b, a)


def _decay_traffic_memory() -> None:
    """Decay and prune edge heat each PIBT call."""
    if not _EDGE_HEAT:
        return
    to_delete: list[tuple[Pos, Pos]] = []
    for edge, heat in _EDGE_HEAT.items():
        new_heat = heat * EDGE_DECAY
        if new_heat < EDGE_PRUNE:
            to_delete.append(edge)
        else:
            _EDGE_HEAT[edge] = new_heat
    for edge in to_delete:
        del _EDGE_HEAT[edge]


def _record_traffic_memory(current_pos: dict[int, Pos], result: dict[int, Pos]) -> None:
    """Record traversed edges from resolved moves."""
    for agent_id, nxt in result.items():
        cur = current_pos.get(agent_id)
        if cur is None or cur == nxt:
            continue
        edge = _norm_edge(cur, nxt)
        _EDGE_HEAT[edge] = _EDGE_HEAT.get(edge, 0.0) + EDGE_ADD


def reset_traffic_memory() -> None:
    """Clear anti-pheromone edge memory between independent runs."""
    _EDGE_HEAT.clear()


def priority_by_distance(
    agents: list[dict],
    distance_fn: Callable[[Pos, Pos], int | None],
) -> list[dict]:
    """Assign priority based on distance helper."""
    for agent in agents:
        d = distance_fn(agent["pos"], agent["goal"])
        agent["priority"] = 1000 - (d if d is not None else 999)
    return agents


def priority_by_role(agents: list[dict], delivering_ids: set[int]) -> list[dict]:
    """Assign role priority while preserving stronger caller-defined priority."""
    for agent in agents:
        existing = float(agent.get("priority", 0.0))
        base = 1000 if agent["id"] in delivering_ids else 0
        role_priority = base + (500 - _manhattan(agent["pos"], agent["goal"]))
        agent["priority"] = max(existing, float(role_priority))
    return agents


def resolve_pibt(
    agents: list[dict],
    blocked: frozenset[Pos],
    width: int,
    height: int,
) -> dict[int, Pos]:
    """Resolve one timestep of collision-free moves for all agents."""
    if not agents:
        return {}

    anti_pheromone_enabled = len(agents) >= MULTI_BOT_ANTI_THRESHOLD
    if anti_pheromone_enabled:
        _decay_traffic_memory()

    agent_by_id: dict[int, dict] = {int(a["id"]): a for a in agents}
    current_pos: dict[int, Pos] = {int(a["id"]): tuple(a["pos"]) for a in agents}
    pos_to_agent: dict[Pos, int] = {tuple(a["pos"]): int(a["id"]) for a in agents}

    result: dict[int, Pos | None] = {agent_id: None for agent_id in agent_by_id}
    claimed: set[Pos] = set()
    resolving: set[int] = set()

    def _preference_list(agent: dict) -> list[Pos]:
        pos = tuple(agent["pos"])
        goal = tuple(agent["goal"])
        custom = agent.get("preference")
        if isinstance(custom, list):
            prefs = [
                tuple(p)
                for p in custom
                if isinstance(p, (list, tuple))
                and len(p) == 2
                and 0 <= int(p[0]) < width
                and 0 <= int(p[1]) < height
                and (int(p[0]), int(p[1])) not in blocked
            ]
        else:
            prefs = _neighbors(pos, blocked, width, height)
            prefs.sort(key=lambda p: _manhattan(p, goal))
        # remove duplicates but preserve order
        deduped: list[Pos] = []
        seen: set[Pos] = set()
        for p in prefs:
            if p in seen:
                continue
            seen.add(p)
            deduped.append(p)
        # staying put is always a final option
        if pos not in seen:
            deduped.append(pos)

        if anti_pheromone_enabled and deduped:
            scored: list[tuple[float, int, Pos]] = []
            for idx, candidate in enumerate(deduped):
                score = float(idx)
                if candidate == pos:
                    score += STAY_BIAS
                else:
                    edge_heat = _EDGE_HEAT.get(_norm_edge(pos, candidate), 0.0)
                    score += edge_heat * EDGE_HEAT_WEIGHT
                scored.append((score, idx, candidate))
            scored.sort(key=lambda x: (x[0], x[1]))
            deduped = [cand for _, _, cand in scored]

        return deduped

    def _assign(agent_id: int, nxt: Pos) -> bool:
        if nxt in claimed:
            return False
        claimed.add(nxt)
        result[agent_id] = nxt
        return True

    def _resolve(agent_id: int, inherited_priority: float, forbidden: frozenset[Pos]) -> bool:
        # Already resolved: valid only if not violating current forbidden set.
        if result[agent_id] is not None:
            return result[agent_id] not in forbidden
        if agent_id in resolving:
            return False

        resolving.add(agent_id)
        try:
            agent = agent_by_id[agent_id]
            pos = current_pos[agent_id]
            local_priority = max(float(agent.get("priority", 0.0)), inherited_priority)
            _ = local_priority  # kept for readability of priority inheritance intent

            for candidate in _preference_list(agent):
                if candidate in forbidden:
                    continue
                if candidate in claimed:
                    continue

                occupant_id = pos_to_agent.get(candidate)
                if occupant_id is not None and occupant_id != agent_id:
                    # Occupant has moved away already?
                    if result[occupant_id] is not None:
                        if result[occupant_id] == candidate:
                            continue  # occupant stayed
                        if result[occupant_id] == pos:
                            continue  # swap
                    else:
                        push_forbidden = set(forbidden)
                        push_forbidden.add(candidate)  # occupant must vacate
                        push_forbidden.add(pos)  # no direct swap
                        pushed = _resolve(
                            occupant_id,
                            inherited_priority=max(local_priority, float(agent_by_id[occupant_id].get("priority", 0.0))),
                            forbidden=frozenset(push_forbidden),
                        )
                        if not pushed:
                            continue
                        if result[occupant_id] in {None, candidate, pos}:
                            continue

                if _assign(agent_id, candidate):
                    return True

            # As a last resort, wait if possible.
            if pos not in forbidden and pos not in claimed:
                return _assign(agent_id, pos)
            return False
        finally:
            resolving.discard(agent_id)

    # Higher priority agents initiate resolution first.
    sorted_agents = sorted(
        agents,
        key=lambda a: (float(a.get("priority", 0.0)), -int(a["id"])),
        reverse=True,
    )
    for agent in sorted_agents:
        agent_id = int(agent["id"])
        if result[agent_id] is None:
            _resolve(agent_id, float(agent.get("priority", 0.0)), frozenset())

    # Safety fallback for any unresolved agent.
    for agent in agents:
        agent_id = int(agent["id"])
        if result[agent_id] is not None:
            continue
        pos = current_pos[agent_id]
        if pos not in claimed:
            _assign(agent_id, pos)
            continue
        for nxt in _neighbors(pos, blocked, width, height):
            if nxt not in claimed:
                _assign(agent_id, nxt)
                break
        if result[agent_id] is None:
            # Degenerate case: keep position even if conflict; should be very rare.
            result[agent_id] = pos

    final_result: dict[int, Pos] = {
        agent_id: result[agent_id] for agent_id in result
    }  # type: ignore[assignment]
    if anti_pheromone_enabled:
        _record_traffic_memory(current_pos, final_result)
    return final_result
