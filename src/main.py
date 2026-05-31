"""Grocery Bot — NM i AI 2026 pre-competition challenge.

Usage:
    python main.py <websocket_url>
    python main.py --scout <websocket_url>          # record game for offline analysis
    python main.py --execute <plan_file> <ws_url>   # replay precomputed plan (TODO)
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time

import orjson
import websockets

from engine import Engine
from scout import Scout
from state import parse_state

# Optional debug instrumentation — not required to run the bot.
try:
    from diagnostic_harness import DiagnosticHarness
except ImportError:  # pragma: no cover
    DiagnosticHarness = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


async def play(
    ws_url: str,
    scout_mode: bool = False,
    map_name: str = "unknown",
    diagnose: bool = False,
    sacrificial: bool = False,
) -> None:
    if sacrificial:
        from sacrificial_engine import SacrificialEngine
        engine = SacrificialEngine()
        logger.info("Using SACRIFICIAL engine (order discovery mode)")
    else:
        engine = Engine()
    scout = Scout() if scout_mode else None
    harness = None
    total_latency = 0.0
    rounds_played = 0

    logger.info(f"Connecting to game server...")

    async with websockets.connect(ws_url, max_size=None) as ws:
        logger.info("Connected! Waiting for game state...")

        async for message in ws:
            data = orjson.loads(message)
            msg_type = data.get("type")

            if msg_type == "game_over":
                logger.info("=" * 50)
                logger.info(f"GAME OVER!")
                logger.info(f"  Score:           {data.get('score', 0)}")
                logger.info(f"  Rounds used:     {data.get('rounds_used', 0)}")
                logger.info(f"  Items delivered: {data.get('items_delivered', 0)}")
                logger.info(f"  Orders completed:{data.get('orders_completed', 0)}")
                if rounds_played > 0:
                    logger.info(f"  Avg latency:     {total_latency / rounds_played:.1f}ms")
                logger.info("=" * 50)
                report = engine.get_pibt_report()
                if report:
                    print("\n=== PIBT Effectiveness Report ===")
                    for key, value in report.items():
                        print(f"  {key}: {value}")
                if harness:
                    print("\n" + harness.generate_report())

                if scout:
                    scout.record_game_over(data)
                    filepath = scout.save(map_name)
                    logger.info(f"Scout data saved to: {filepath}")
                break

            if msg_type == "game_state":
                start_time = time.perf_counter()

                # Dump first round: full grid visualization
                if data.get("round", 0) == 0:
                    W = data['grid']['width']
                    H = data['grid']['height']
                    walls_set = {tuple(w) for w in data['grid']['walls']}
                    items_map = {tuple(i['position']): i['type'][0] for i in data['items']}
                    bot_pos = tuple(data['bots'][0]['position'])
                    drop = tuple(data['drop_off'])
                    drop_zones = {tuple(z) for z in data.get('drop_off_zones', [data['drop_off']])}
                    # All item x-coords (shelf columns)
                    item_xs = sorted({i['position'][0] for i in data['items']})
                    logger.info(f"Shelf columns (from items): {item_xs}")
                    logger.info(f"All items: {[(i['id'], i['type'], i['position']) for i in data['items']]}")
                    # Draw grid
                    for y in range(H):
                        row = ""
                        for x in range(W):
                            p = (x, y)
                            if p == bot_pos:
                                row += "B"
                            elif p in drop_zones:
                                row += "D"
                            elif p in items_map:
                                row += items_map[p]
                            elif p in walls_set:
                                row += "#"
                            else:
                                row += "."
                        logger.info(f"  {y}: {row}")
                    # Log raw response for round 0
                    logger.info(f"drop_off_zones: {data.get('drop_off_zones', 'N/A')}")

                # Record for scout mode
                if scout:
                    scout.record_state(data)

                # Parse and decide
                state = parse_state(orjson.dumps(data))
                actions = engine.decide(state)
                if diagnose:
                    if harness is None:
                        harness = DiagnosticHarness(state.max_rounds, len(state.bots))
                    harness.process_round(data, actions)

                # Send response
                response = orjson.dumps({"actions": actions}).decode()
                if data.get("round", 0) < 3:
                    logger.info(f"SENDING: {response}")
                # Debug: log pick_up actions with item presence check
                for a in actions:
                    if a.get("action") == "pick_up":
                        bot_data = next((b for b in data["bots"] if b["id"] == a["bot"]), None)
                        target_item = next((i for i in data["items"] if i["id"] == a.get("item_id")), None)
                        in_list = target_item is not None
                        item_pos = target_item["position"] if target_item else "MISSING"
                        logger.info(f"  PICK_UP r{data['round']}: bot{a['bot']} at {bot_data['position'] if bot_data else '?'} "
                                     f"inv={bot_data['inventory'] if bot_data else '?'} "
                                     f"item={a.get('item_id')} in_list={in_list} item_pos={item_pos}")
                await ws.send(response)

                latency_ms = (time.perf_counter() - start_time) * 1000
                total_latency += latency_ms
                rounds_played += 1

                # Log every round for first 5, then every 10
                if state.round < 5 or state.round % 10 == 0:
                    active = state.active_order
                    order_info = ""
                    if active:
                        remaining = sum(active.items_remaining.values())
                        order_info = f" | order {active.id}: {remaining} items left"
                    inventories = [
                        f"bot{b.id}:{len(b.inventory)}" for b in state.bots
                    ]
                    bot_positions = [
                        f"bot{b.id}@{b.position}" for b in state.bots
                    ]
                    action_summary = [
                        f"bot{a['bot']}:{a['action']}" for a in actions
                    ]
                    logger.info(
                        f"Round {state.round:3d}/{state.max_rounds} | "
                        f"Score: {state.score:3d} | "
                        f"Pos: {', '.join(bot_positions)} | "
                        f"Inv: {', '.join(inventories)} | "
                        f"Act: {', '.join(action_summary)} | "
                        f"{latency_ms:.1f}ms{order_info}"
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Grocery Bot — NM i AI 2026")
    parser.add_argument("ws_url", help="WebSocket URL (wss://game-dev.ainm.no/ws?token=...)")
    parser.add_argument("--scout", action="store_true", help="Record game for offline analysis")
    parser.add_argument("--map", default="unknown", help="Map name for scout logs (easy/medium/hard/expert)")
    parser.add_argument("--diagnose", action="store_true", help="Enable diagnostics")
    parser.add_argument("--sacrificial", action="store_true",
                        help="Use sacrificial engine for fast order discovery")
    args = parser.parse_args()

    logger.info(f"Grocery Bot starting | scout={args.scout} | map={args.map}")

    try:
        asyncio.run(
            play(
                args.ws_url,
                scout_mode=args.scout,
                map_name=args.map,
                diagnose=args.diagnose,
                sacrificial=args.sacrificial,
            )
        )
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
