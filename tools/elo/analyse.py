"""Run the collected games through the app's Stockfish analysis.

    .venv/bin/python -m tools.elo.analyse [--minutes 90]

Saves one slim analysis per game in data/elo/analysis/ and skips games already
done, so it can be stopped and resumed. Games are taken in an order that keeps
rating bins balanced however early it stops.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from server import analysis

ROOT = Path(__file__).resolve().parents[2]
GAMES = ROOT / "data" / "elo" / "games.jsonl"
OUT = ROOT / "data" / "elo" / "analysis"
NODES = analysis.DEPTHS["fast"]


def balanced_order(games: list[dict]) -> list[dict]:
    """Every (rating bin, time class) cell advances at the same relative pace,
    so the set stays balanced however early the run stops."""
    cells = defaultdict(list)
    for g in games:
        cells[(g["bin"], g["time_class"])].append(g)
    keyed = [(i / len(cell), key, g) for key, cell in sorted(cells.items()) for i, g in enumerate(cell)]
    return [g for _, _, g in sorted(keyed, key=lambda t: t[:2])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=None, help="stop after this long")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pool = analysis.EnginePool()
    start = time.time()
    done = failed = 0
    skipped: set[str] = set()
    out_of_time = lambda: args.minutes and time.time() - start > args.minutes * 60
    try:
        while not out_of_time():
            # Re-read each round: the collector may still be adding games.
            games = [json.loads(line) for line in GAMES.read_text().splitlines()]
            todo = [g for g in balanced_order(games)
                    if g["id"] not in skipped and not (OUT / f"{g['id']}.json").exists()]
            print(f"{len(games)} games collected, {len(todo)} to analyse at {NODES} nodes", flush=True)
            if not todo:
                break
            for g in todo:
                if out_of_time():
                    break
                try:
                    data = analysis.analyse_game(g["pgn"], pool, NODES)
                except Exception as e:           # a bad PGN or an engine hiccup: skip the game
                    failed += 1
                    skipped.add(g["id"])
                    print("failed", g["id"], repr(e)[:120], flush=True)
                    continue
                for pos in data["positions"]:
                    pos.pop("pv", None)
                data.pop("headers", None)
                tmp = OUT / f"{g['id']}.tmp"
                tmp.write_text(json.dumps(data))
                tmp.replace(OUT / f"{g['id']}.json")
                done += 1
                if done % 25 == 0:
                    print(f"{done} analysed, {(time.time() - start) / done:.1f}s per game", flush=True)
    finally:
        pool.close()
    print(f"finished: {done} analysed, {failed} failed, {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
