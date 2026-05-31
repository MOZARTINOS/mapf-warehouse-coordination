"""Minimal local state model and parser for the grocery bot."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from typing import Any

Pos = tuple[int, int]

DIRS: dict[str, Pos] = {
    "move_up": (0, -1),
    "move_down": (0, 1),
    "move_left": (-1, 0),
    "move_right": (1, 0),
}


@dataclass(frozen=True)
class Item:
    id: str
    type: str
    position: Pos


@dataclass
class Bot:
    id: int
    position: Pos
    inventory: list[str]


@dataclass
class Order:
    id: str
    items_required: list[str]
    items_delivered: list[str]
    complete: bool
    status: str | None = None

    @property
    def items_remaining(self) -> Counter[str]:
        required = Counter(self.items_required)
        delivered = Counter(self.items_delivered)
        return +(required - delivered)


@dataclass
class GameState:
    round: int
    max_rounds: int
    width: int
    height: int
    walls: frozenset[Pos]
    bots: list[Bot]
    items: list[Item]
    orders: list[Order]
    drop_off: Pos
    drop_off_zones: tuple[Pos, ...]
    score: int
    active_order_index: int
    total_orders: int

    @property
    def active_order(self) -> Order | None:
        for order in self.orders:
            if order.status == "active":
                return order
        if 0 <= self.active_order_index < len(self.orders):
            return self.orders[self.active_order_index]
        return None

    @property
    def preview_order(self) -> Order | None:
        for order in self.orders:
            if order.status == "preview":
                return order
        active = self.active_order
        if active is None:
            return None
        try:
            idx = self.orders.index(active)
        except ValueError:
            return None
        nxt = idx + 1
        if 0 <= nxt < len(self.orders):
            return self.orders[nxt]
        return None


def _to_pos(raw: Any) -> Pos:
    return (int(raw[0]), int(raw[1]))


def parse_state(raw: bytes | bytearray | str | dict[str, Any]) -> GameState:
    """Parse server game_state payload into local dataclasses."""
    if isinstance(raw, (bytes, bytearray)):
        data = json.loads(raw)
    elif isinstance(raw, str):
        data = json.loads(raw)
    elif isinstance(raw, dict):
        data = raw
    else:
        raise TypeError(f"Unsupported state payload type: {type(raw)}")

    grid = data["grid"]
    walls = frozenset(_to_pos(w) for w in grid.get("walls", []))
    bots = [
        Bot(
            id=int(b["id"]),
            position=_to_pos(b["position"]),
            inventory=list(b.get("inventory", [])),
        )
        for b in data.get("bots", [])
    ]
    items = [
        Item(
            id=str(i["id"]),
            type=str(i["type"]),
            position=_to_pos(i["position"]),
        )
        for i in data.get("items", [])
    ]
    orders = [
        Order(
            id=str(o["id"]),
            items_required=list(o.get("items_required", [])),
            items_delivered=list(o.get("items_delivered", [])),
            complete=bool(o.get("complete", False)),
            status=o.get("status"),
        )
        for o in data.get("orders", [])
    ]

    dz_raw = data.get("drop_off_zones")
    if dz_raw:
        drop_off_zones = tuple(_to_pos(z) for z in dz_raw)
    else:
        drop_off_zones = (_to_pos(data["drop_off"]),)

    return GameState(
        round=int(data.get("round", 0)),
        max_rounds=int(data.get("max_rounds", 0)),
        width=int(grid["width"]),
        height=int(grid["height"]),
        walls=walls,
        bots=bots,
        items=items,
        orders=orders,
        drop_off=_to_pos(data["drop_off"]),
        drop_off_zones=drop_off_zones,
        score=int(data.get("score", 0)),
        active_order_index=int(data.get("active_order_index", 0)),
        total_orders=int(data.get("total_orders", len(orders))),
    )
