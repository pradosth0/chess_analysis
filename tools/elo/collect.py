"""Collect rated Chess.com games spread evenly across rating levels.

The public API has no "random game" endpoint, so this samples players (random
members of a few countries, titled players for the top end, then opponents met
along the way) and takes a few games from each player's latest month.

    .venv/bin/python -m tools.elo.collect

Appends to data/elo/games.jsonl and can be re-run to top up.
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

from server import chesscom

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "elo" / "games.jsonl"
API = "https://api.chess.com/pub"

EDGES = list(range(500, 2400, 200))          # bins: <500, 500-699, ... 2100-2299, 2300+
TARGET = {"rapid": 70, "blitz": 40, "bullet": 15}   # games per bin
COUNTRIES = ["US", "IN", "FR", "DE", "BR", "GB", "ES", "PH", "CA", "PL"]
TITLES = ["NM", "CM", "FM", "IM", "GM", "WFM", "WCM", "WIM"]
PER_PLAYER = 2            # games kept per player and time class
MIN_MONTH_GAMES = 8       # skip barely active accounts
MAX_RATING_SWING = 300    # skip accounts whose rating is still settling
MAX_PROBES = 3000


def bin_of(rating: float) -> int:
    return sum(rating >= e for e in EDGES)


def get(url: str):
    for attempt in range(3):
        try:
            return chesscom._get(url)
        except chesscom.ChessComError as e:
            if "rate-limiting" in str(e):
                time.sleep(10 * (attempt + 1))
                continue
            return None
    return None


def usable(g: dict) -> bool:
    w, b = g.get("white", {}), g.get("black", {})
    if g.get("rules") != "chess" or not g.get("rated") or g.get("time_class") not in TARGET:
        return False
    if not g.get("pgn") or not g.get("uuid") or "initial_setup" in g and not g["initial_setup"].startswith("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq"):
        return False
    if not isinstance(w.get("rating"), int) or not isinstance(b.get("rating"), int):
        return False
    plies = len(g.get("tcn", "")) // 2
    return 30 <= plies <= 170 and abs(w["rating"] - b["rating"]) <= 400


def main() -> None:
    rng = random.Random()        # a fresh sample of players on every run
    OUT.parent.mkdir(parents=True, exist_ok=True)
    have: dict[tuple[int, str], int] = defaultdict(int)
    seen_games: set[str] = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            g = json.loads(line)
            seen_games.add(g["id"])
            have[(g["bin"], g["time_class"])] += 1

    def need(b: int, tc: str) -> int:
        return max(0, TARGET[tc] - have[(b, tc)])

    def bin_need(b: int) -> int:
        return sum(need(b, tc) for tc in TARGET)

    random_seeds: list[str] = []
    for c in COUNTRIES:
        d = get(f"{API}/country/{c}/players")
        if d:
            random_seeds += rng.sample(d["players"], min(400, len(d["players"])))
    titled: list[str] = []
    for t in TITLES:
        d = get(f"{API}/titled/{t}")
        if d:
            titled += d["players"]
    rng.shuffle(random_seeds)
    rng.shuffle(titled)
    known: dict[int, list[str]] = defaultdict(list)   # opponents met, by rating bin
    probed: set[str] = set()
    print(f"seeds: {len(random_seeds)} random, {len(titled)} titled", flush=True)

    out = OUT.open("a")
    probes = 0
    while probes < MAX_PROBES:
        open_bins = sorted((b for b in range(len(EDGES) + 1) if bin_need(b)), key=bin_need, reverse=True)
        if not open_bins:
            break
        user = None
        for b in open_bins:                       # most under-filled bin first
            while known[b]:
                cand = known[b].pop()
                if cand not in probed:
                    user = cand
                    break
            if user:
                break
        if not user:
            pool = titled if (open_bins[0] >= 9 and titled) else random_seeds or titled
            if not pool:
                break
            user = pool.pop().lower()
            if user in probed:
                continue
        probed.add(user)
        probes += 1
        archives = get(f"{API}/player/{user}/games/archives")
        if not archives or not archives.get("archives"):
            continue
        month = get(archives["archives"][-1])
        games = [g for g in (month or {}).get("games", []) if usable(g)]
        if len(games) < MIN_MONTH_GAMES:
            continue
        by_class: dict[str, list[dict]] = defaultdict(list)
        for g in games:
            side = "white" if g["white"]["username"].lower() == user else "black"
            other = "black" if side == "white" else "white"
            by_class[g["time_class"]].append(g)
            opp = g[other]["username"].lower()
            ob = bin_of(g[other]["rating"])
            if opp not in probed and bin_need(ob) and len(known[ob]) < 400:
                known[ob].append(opp)
            g["_own"] = g[side]["rating"]
        for tc, lst in by_class.items():
            own = [g["_own"] for g in lst]
            if len(lst) < 4 or max(own) - min(own) > MAX_RATING_SWING:
                continue
            rng.shuffle(lst)
            kept = 0
            for g in lst:
                b = bin_of((g["white"]["rating"] + g["black"]["rating"]) / 2)
                if kept >= PER_PLAYER or g["uuid"] in seen_games or not need(b, tc):
                    continue
                seen_games.add(g["uuid"])
                have[(b, tc)] += 1
                kept += 1
                out.write(json.dumps({
                    "id": g["uuid"], "time_class": tc, "time_control": g.get("time_control"), "bin": b,
                    "plies": len(g["tcn"]) // 2, "end_time": g.get("end_time"),
                    "white": {"rating": g["white"]["rating"], "result": g["white"]["result"]},
                    "black": {"rating": g["black"]["rating"], "result": g["black"]["result"]},
                    "pgn": g["pgn"],
                }) + "\n")
        out.flush()
        if probes % 25 == 0:
            row = " ".join(f"{sum(have[(b, tc)] for tc in TARGET):3d}" for b in range(len(EDGES) + 1))
            print(f"probes {probes:4d} | games per bin: {row} | total {sum(have.values())}", flush=True)
    out.close()
    print("done:", sum(have.values()), "games after", probes, "probes")
    for tc in TARGET:
        print(f"  {tc:6s}", " ".join(f"{have[(b, tc)]:3d}" for b in range(len(EDGES) + 1)))


if __name__ == "__main__":
    sys.exit(main())
