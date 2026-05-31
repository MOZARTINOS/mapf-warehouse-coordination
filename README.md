# MAPF Warehouse-Robot Controller — NM i AI 2026 (Qualification)

A multi-agent pathfinding (MAPF) controller for the **grocery warehouse-robot**
qualification task of NM i AI 2026 (the Norwegian AI Championship). Up to **20
robots** pick and deliver order items on a tight grid where shelves form
**one-cell-wide aisles** — so the hard part isn't *where* to go, it's getting 20
agents through corridors that have no room to dodge, for up to 500 rounds,
without deadlocking.

**Result: 15th of 380 teams, entered solo.**

## The core idea: the game is deterministic per day

The biggest lever wasn't a smarter real-time policy — it was noticing that each
day's game is **deterministic given the same actions**. That turns a reactive
problem into an *offline optimization* one:

```
scout  →  record a full game (orders, layout, timings)
optimize → solve the whole day offline against a local simulator
execute → replay the optimized plan on the live server
```

Most teams solve round-by-round in real time. Solving the day in advance — with
full foreknowledge of which orders appear when — was the edge.

## Architecture, built as a measured optimization ladder

Each layer was added only after it measurably beat the previous one on a recorded
scout log (`offline_sim.py` is the local scorer used to prove every step):

1. **Greedy assignment + pre-picking** (`engine.py`) — a centralized dispatcher
   assigns bots to items by total ring-cost, balances drop-off queues, and
   **pre-picks** items for the *next* order while still delivering the current
   one. Completing a whole order is worth ~2.25× the per-item points, so
   pre-picking is the single highest-value optimization.
2. **One-way aisle orientation** — orienting corridors into one-way lanes removed
   most head-on conflicts before they happened (**+129%** on the nightmare map).
3. **PIBT collision resolution** (`pibt.py`) — Priority Inheritance with
   Backtracking. Its *push* mechanism chains agent displacements down a corridor,
   which is exactly what one-cell aisles need; benchmarked against PBS, CBS,
   EECBS, ICTS and LaCAM as drop-in resolvers.
4. **Anti-deadlock / anti-oscillation layer** — swap detection (blocks A→B / B→A
   trades), stuck detection (≥5 bots), oscillation redirect + wait cooldowns, and
   congestion penalties that steer bots away from jammed regions.
5. **Full-game planner** (`full_game_planner.py`) — two-phase: a foreknowledge
   phase that plans against the known order stream, then a reactive-greedy phase
   for orders the scout never saw on the live server.

## Files
| File | Role |
|------|------|
| `state.py` | Frozen dataclasses + JSON game-state parser |
| `pathfinding.py` | BFS, distance maps, `PathCache`, action helpers |
| `path_cache.py` | Cached path lookups |
| `engine.py` | Centralized decision engine — assignment, pre-picking, navigation |
| `pibt.py` | PIBT collision resolver + one-way aisle preferences |
| `pibt_logger.py` | PIBT diagnostics |
| `full_game_planner.py` | Two-phase offline planner (foreknowledge + reactive) |
| `offline_sim.py` | Local game simulator / scorer used to tune every layer |
| `scout.py` | Game-state recorder |
| `main.py` | WebSocket client that runs the engine live |

## Running

```bash
pip install -r requirements.txt

# Plan a full day offline from a recorded scout log:
python src/full_game_planner.py path/to/scout_log.json -o plan.json

# Score a plan locally:
python src/offline_sim.py path/to/scout_log.json

# Run the engine live (token from the competition; never hardcode it):
python src/main.py "wss://<game-server>/ws?token=$GAME_TOKEN"
```

## Notes on this repo
This is a sanitized public extract of the qualification solution — the clean core
of the controller only. No credentials, scout logs, competition data, or live
endpoints are included; the live runner reads its token from the WebSocket URL
you pass it.

## License
MIT — see [LICENSE](LICENSE).
