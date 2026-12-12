"""Fetch a player's most recent games from Chess.com's public API."""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.chess.com/pub/player/{user}/games/archives"
USER_AGENT = "chess-review-local/0.1"
USERNAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,50}$")
DRAWS = {"agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient"}


class ChessComError(Exception):
    pass


def _get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise ChessComError("No Chess.com account with that username.") from e
        if e.code == 429:
            raise ChessComError("Chess.com is rate-limiting requests. Try again in a minute.") from e
        raise ChessComError(f"Chess.com returned an error ({e.code}).") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise ChessComError("Could not reach Chess.com. Check your connection.") from e


def _opening_name(eco_url: str | None) -> str | None:
    if not eco_url:
        return None
    slug = urllib.parse.unquote(eco_url.rstrip("/").rsplit("/", 1)[-1])
    slug = re.sub(r"-\d+\..*$", "", slug)  # drop trailing move list such as "-3.Nc3-Qd8"
    return slug.replace("-", " ").strip() or None


def _normalise(game: dict, username: str) -> dict | None:
    if game.get("rules") != "chess" or not game.get("pgn") or not game.get("uuid"):
        return None
    white, black = game["white"], game["black"]
    user_is_white = white["username"].lower() == username.lower()
    me = white if user_is_white else black
    code = me.get("result")
    outcome = "win" if code == "win" else "draw" if code in DRAWS else "loss"
    return {
        "id": game["uuid"],
        "url": game.get("url"),
        "end_time": game.get("end_time"),
        "time_class": game.get("time_class"),
        "time_control": game.get("time_control"),
        "rated": game.get("rated"),
        "opening": _opening_name(game.get("eco")),
        "white": {"username": white["username"], "rating": white.get("rating"), "result": white.get("result")},
        "black": {"username": black["username"], "rating": black.get("rating"), "result": black.get("result")},
        "user_color": "w" if user_is_white else "b",
        "outcome": outcome,
        "pgn": game["pgn"],
    }


def fetch_recent(username: str, limit: int = 30) -> list[dict]:
    """Newest games first, walking back through monthly archives until `limit`."""
    if not USERNAME_RE.match(username):
        raise ChessComError("That does not look like a Chess.com username.")
    archives = _get(API.format(user=username.lower())).get("archives", [])
    games: list[dict] = []
    for url in reversed(archives):
        if not url.startswith("https://api.chess.com/pub/player/"):
            continue
        month = [_normalise(g, username) for g in _get(url).get("games", [])]
        month = [g for g in month if g]
        month.sort(key=lambda g: g["end_time"] or 0, reverse=True)
        games.extend(month)
        if len(games) >= limit:
            break
    return games[:limit]
