"""Local web server: Chess.com games in, Stockfish review out.

Run:  .venv/bin/python -m server.app   then open http://127.0.0.1:8765
"""
from __future__ import annotations

import atexit
import json
import mimetypes
import os
import re
import shutil
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import analysis, chesscom, commentary, elo

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "static"
DATA = ROOT / "data"
GAMES_DIR = DATA / "games"
ANALYSIS_DIR = DATA / "analysis"
COACH_DIR = DATA / "commentary"
CONFIG_FILE = DATA / "config.json"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}
ID_RE = re.compile(r"^[0-9a-f-]{36}$")

pool = analysis.EnginePool()
# Alternative moves tried on the board get an engine of their own, so they are
# answered at once even while a whole game is being analysed.
explore_pool = analysis.EnginePool(size=1)
atexit.register(pool.close)
atexit.register(explore_pool.close)
jobs: dict[str, dict] = {}          # game id -> {"status", "done", "total", "error", "accuracy", "with_coach"}
jobs_lock = threading.Lock()
engine_turn = threading.Lock()      # one game is analysed at a time
coach_jobs: dict[str, dict] = {}    # game id -> {"status", "error", "started"}


# ------------------------------------------------------------- storage ---

def _games_file(username: str) -> Path:
    return GAMES_DIR / f"{username.lower()}.json"


def _analysis_file(game_id: str) -> Path:
    return ANALYSIS_DIR / f"{game_id}.json"


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _save(path: Path, obj, private: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600 if private else 0o644)
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f)
    tmp.replace(path)


def _coach_file(game_id: str) -> Path:
    return COACH_DIR / f"{game_id}.json"


def _config() -> dict:
    """Coach settings. The API key, if the user saved one, stays on this machine."""
    cfg = dict(commentary.DEFAULTS)
    saved = _load(CONFIG_FILE) or {}
    cfg.update({k: v for k, v in saved.items() if k in ("provider", "model", "effort", "api_key")})
    return cfg


def _find_game(username: str, game_id: str) -> dict | None:
    for g in _load(_games_file(username)) or []:
        if g["id"] == game_id:
            return g
    return None


def _summary_of(game_id: str) -> dict | None:
    a = _load(_analysis_file(game_id))
    if not a:
        return None
    return {"w": a["summary"]["w"]["accuracy"], "b": a["summary"]["b"]["accuracy"]}


# ----------------------------------------------------------------- api ---

class ApiError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _username(q: dict) -> str:
    username = (q.get("username") or "").strip()
    if not chesscom.USERNAME_RE.match(username):
        raise ApiError("Enter a Chess.com username.")
    return username


def _game_id(q: dict) -> str:
    game_id = (q.get("id") or "").strip()
    if not ID_RE.match(game_id):
        raise ApiError("Unknown game.")
    return game_id


def api_games(q: dict) -> dict:
    username = _username(q)
    limit = max(1, min(100, int(q.get("limit") or 30)))
    stale = False
    known = {g["id"] for g in _load(_games_file(username)) or []}
    fresh: set[str] = set()
    try:
        games = chesscom.fetch_recent(username, limit)
        _save(_games_file(username), games)
        # New since the previous fetch. The first fetch of a username has nothing
        # to compare with, so nothing counts as new.
        fresh = {g["id"] for g in games} - known if known else set()
    except chesscom.ChessComError as e:
        games = _load(_games_file(username))
        if not games:
            raise ApiError(str(e), 502)
        stale = True
    listing = []
    for g in games:
        item = {k: v for k, v in g.items() if k != "pgn"}
        item["accuracy"] = _summary_of(g["id"])
        item["new"] = g["id"] in fresh
        listing.append(item)
    return {"username": username, "games": listing, "stale": stale}


def api_game(q: dict) -> dict:
    username, game_id = _username(q), _game_id(q)
    game = _find_game(username, game_id)
    if not game:
        raise ApiError("Game not found. Fetch the games again.", 404)
    cached = _load(_analysis_file(game_id))
    body = cached or analysis.read_game(game["pgn"])
    coach = _load(_coach_file(game_id)) if cached else None
    estimate = None
    if cached:
        try:        # computed on read, so a retrained model applies to old analyses too
            estimate = elo.estimate(cached, game)
        except Exception:
            traceback.print_exc()
    return {"game": {k: v for k, v in game.items() if k != "pgn"}, "analysed": bool(cached), "coach": coach,
            "elo": estimate, **body}


def _job_view(game_id: str) -> dict:
    """Where the analysis and the coach review of one game stand, for the UI."""
    job = jobs.get(game_id)
    coach = coach_jobs.get(game_id)
    view = {"status": "done", "done": 0, "total": 0, "error": None, "accuracy": None, "with_coach": False}
    if job:
        view.update({k: job[k] for k in view})
    view["coach"] = coach and {"status": coach["status"], "error": coach["error"],
                               "elapsed": int(time.time() - coach["started"])}
    return view


def _run_job(game_id: str, game: dict, nodes: int) -> None:
    job = jobs[game_id]
    try:
        with engine_turn:
            job["status"] = "running"

            def progress(done: int, total: int) -> None:
                job["done"], job["total"] = done, total

            result = analysis.analyse_game(game["pgn"], pool, nodes, progress)
        _save(_analysis_file(game_id), result)
        job["accuracy"] = {"w": result["summary"]["w"]["accuracy"], "b": result["summary"]["b"]["accuracy"]}
        if job["with_coach"]:
            _start_coach(game_id, game, _load(_analysis_file(game_id)))
        job["status"] = "done"
    except Exception as e:  # surfaced to the UI
        traceback.print_exc()
        job["status"] = "error"
        job["error"] = str(e) or e.__class__.__name__


def api_analyse(body: dict) -> dict:
    username, game_id = _username(body), _game_id(body)
    nodes = analysis.DEPTHS.get(body.get("depth") or "standard")
    if nodes is None:
        raise ApiError("Unknown depth.")
    game = _find_game(username, game_id)
    if not game:
        raise ApiError("Game not found. Fetch the games again.", 404)
    with_coach = body.get("coach") is True
    with jobs_lock:
        job = jobs.get(game_id)
        if job and job["status"] in ("queued", "running"):
            job["with_coach"] = job["with_coach"] or with_coach
        else:
            jobs[game_id] = {"status": "queued", "done": 0, "total": 0, "error": None, "accuracy": None,
                             "with_coach": with_coach}
            threading.Thread(target=_run_job, args=(game_id, game, nodes), daemon=True).start()
        return _job_view(game_id)


def api_jobs(_q: dict) -> dict:
    """Every analysis and coach review started since the server came up."""
    with jobs_lock:
        return {"jobs": {game_id: _job_view(game_id) for game_id in set(jobs) | set(coach_jobs)}}


def api_legal(q: dict) -> dict:
    try:
        return analysis.legal_moves(q.get("fen") or "")
    except ValueError:
        raise ApiError("Unknown position.")


def api_explore(body: dict) -> dict:
    """One alternative move: evaluate the position it leads to and label it."""
    nodes, before = body.get("nodes"), body.get("before")
    if nodes not in analysis.DEPTHS.values():
        raise ApiError("Unknown depth.")
    cp = before.get("cp") if isinstance(before, dict) else None
    best = before.get("best_uci") if isinstance(before, dict) else None
    prev_loss = body.get("prev_loss") or 0
    if (type(cp) is not int or abs(cp) > analysis.MATE_CP or not isinstance(best, (str, type(None)))
            or type(prev_loss) not in (int, float) or not 0 <= prev_loss <= 100):
        raise ApiError("Bad request.")
    try:
        return analysis.explore_move(str(body.get("fen") or ""), str(body.get("uci") or ""), cp, best,
                                     float(prev_loss), explore_pool, nodes)
    except ValueError:
        raise ApiError("That move cannot be played here.")


def api_coach_settings(_q: dict) -> dict:
    cfg = _config()
    return {
        "provider": cfg["provider"], "model": cfg["model"], "effort": cfg["effort"],
        "has_api_key": bool(cfg.get("api_key")),            # the key itself is never sent back
        "env_api_key": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "claude_cli": bool(shutil.which("claude")),
        "models": [{"id": k, **v} for k, v in commentary.MODELS.items()],
        "efforts": commentary.EFFORTS,
    }


def api_coach_settings_save(body: dict) -> dict:
    cfg = _config()
    for key, allowed in (("provider", commentary.PROVIDERS), ("model", commentary.MODELS), ("effort", commentary.EFFORTS)):
        if key in body:
            if body[key] not in allowed:
                raise ApiError(f"Unknown {key}.")
            cfg[key] = body[key]
    if "api_key" in body:
        key = str(body["api_key"] or "").strip()
        if key and (len(key) > 300 or not key.isprintable() or " " in key):
            raise ApiError("That does not look like an API key.")
        if key:
            cfg["api_key"] = key
        else:
            cfg.pop("api_key", None)
    _save(CONFIG_FILE, cfg, private=True)
    return api_coach_settings({})


def _run_coach(job: dict, game_id: str, game: dict, data: dict, cfg: dict) -> None:
    try:
        _save(_coach_file(game_id), commentary.review(game, data, cfg))
        job["status"] = "done"
    except commentary.CoachError as e:
        job["status"], job["error"] = "error", str(e)
    except Exception as e:
        traceback.print_exc()
        job["status"], job["error"] = "error", str(e) or e.__class__.__name__


def _start_coach(game_id: str, game: dict, data: dict) -> None:
    with jobs_lock:
        job = coach_jobs.get(game_id)
        if job and job["status"] == "running":
            return
        coach_jobs[game_id] = job = {"status": "running", "error": None, "started": time.time()}
        meta = {k: v for k, v in game.items() if k != "pgn"}
        threading.Thread(target=_run_coach, args=(job, game_id, meta, data, _config()), daemon=True).start()


def api_coach(body: dict) -> dict:
    username, game_id = _username(body), _game_id(body)
    game = _find_game(username, game_id)
    data = _load(_analysis_file(game_id))
    if not game or not data:
        raise ApiError("Analyse the game with Stockfish first.", 409)
    _start_coach(game_id, game, data)
    return _job_view(game_id)


GET_ROUTES = {"/api/games": api_games, "/api/game": api_game, "/api/jobs": api_jobs, "/api/legal": api_legal,
              "/api/coach/settings": api_coach_settings}
POST_ROUTES = {"/api/analyse": api_analyse, "/api/coach": api_coach, "/api/coach/settings": api_coach_settings_save,
               "/api/explore": api_explore}


# ---------------------------------------------------------------- http ---

class Handler(BaseHTTPRequestHandler):
    server_version = "ChessReview/0.1"

    def log_message(self, fmt, *args):  # quiet, errors still print
        if len(args) > 1 and str(args[1])[:1] in ("4", "5"):
            super().log_message(fmt, *args)

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, obj) -> None:
        self._send(status, json.dumps(obj).encode(), "application/json")

    def _call(self, fn, arg: dict) -> None:
        try:
            self._json(200, fn(arg))
        except ApiError as e:
            self._json(e.status, {"error": str(e)})
        except Exception as e:
            traceback.print_exc()
            self._json(500, {"error": str(e) or e.__class__.__name__})

    def _local(self) -> bool:
        """Refuse requests addressed to any other name (DNS rebinding): this
        server can spend money on the user's behalf."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        if host in LOCAL_HOSTS:
            return True
        self._json(403, {"error": "This server only answers on localhost."})
        return False

    def do_GET(self):
        if not self._local():
            return
        url = urlparse(self.path)
        if url.path in GET_ROUTES:
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            return self._call(GET_ROUTES[url.path], q)
        rel = "index.html" if url.path == "/" else url.path.lstrip("/")
        target = (STATIC / rel).resolve()
        if STATIC.resolve() not in target.parents or not target.is_file():
            return self._send(404, b"Not found", "text/plain")
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype.endswith("javascript"):
            ctype += "; charset=utf-8"
        self._send(200, target.read_bytes(), ctype)

    def do_POST(self):
        if not self._local():
            return
        url = urlparse(self.path)
        if url.path not in POST_ROUTES:
            return self._send(404, b"Not found", "text/plain")
        # Same-origin only: a page on another site must not be able to start jobs.
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc != self.headers.get("Host"):
            return self._json(403, {"error": "Cross-origin request refused."})
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return self._json(400, {"error": "Bad request."})
        self._call(POST_ROUTES[url.path], body)


def main() -> None:
    port = int(os.environ.get("PORT", "8765"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Chess review running at http://127.0.0.1:{port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        pool.close()
        explore_pool.close()


if __name__ == "__main__":
    main()
