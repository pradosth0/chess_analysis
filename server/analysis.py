"""Stockfish evaluation of a game and classification of every move."""
from __future__ import annotations

import io
import math
import os
import queue
import re
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine
import chess.pgn

PIECE_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}

# Search budget per position (nodes). Stockfish reaches roughly depth 15 / 18 / 21.
DEPTHS = {"fast": 50_000, "standard": 150_000, "deep": 500_000}

# Win-probability lost (percentage points, mover's point of view) -> label.
THRESHOLDS = [(2.0, "excellent"), (5.0, "good"), (10.0, "inaccuracy"), (20.0, "mistake")]
CLASSES = ["brilliant", "best", "excellent", "good", "inaccuracy", "mistake", "miss", "blunder", "forced"]

MATE_CP = 100_000


# ---------------------------------------------------------------- scoring ---

def win_pct(cp: int) -> float:
    """Win probability (0-100) for the side whose centipawn score is `cp`."""
    cp = max(-1500, min(1500, cp))
    return 50 + 50 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)


def move_accuracy(loss: float) -> float:
    return max(0.0, min(100.0, 103.1668 * math.exp(-0.04354 * max(0.0, loss)) - 3.1669))


# ------------------------------------------------------------- sacrifices ---

def _captured_value(board: chess.Board, move: chess.Move) -> int:
    if board.is_en_passant(move):
        return 1
    victim = board.piece_at(move.to_square)
    return PIECE_VALUE[victim.piece_type] if victim else 0


def see_capture(board: chess.Board, move: chess.Move) -> int:
    """Static exchange evaluation: material the side to move nets by starting
    an exchange with the capture `move` (each side recaptures with its least
    valuable piece and may stop when recapturing would lose material)."""
    gain = _captured_value(board, move)
    after = board.copy(stack=False)
    after.push(move)
    replies = [m for m in after.legal_moves if m.to_square == move.to_square and after.is_capture(m)]
    if not replies:
        return gain
    reply = min(replies, key=lambda m: PIECE_VALUE[after.piece_at(m.from_square).piece_type])
    return gain - max(0, see_capture(after, reply))


def sacrifice_value(board: chess.Board, move: chess.Move) -> int:
    """Net material (in pawns) that `move` lets the opponent win by capturing a
    piece (not a pawn), after subtracting whatever `move` itself captured.
    A value of 2 or more means a real piece or exchange sacrifice."""
    captured = _captured_value(board, move)
    after = board.copy(stack=False)
    after.push(move)
    if after.is_game_over():
        return 0
    worst = 0
    for cap in after.legal_moves:
        if not after.is_capture(cap) or after.is_en_passant(cap):
            continue
        victim = after.piece_at(cap.to_square)
        if victim is None or victim.piece_type == chess.PAWN:
            continue
        if move.promotion and cap.to_square == move.to_square:
            continue  # a freshly promoted piece being taken only costs a pawn
        worst = max(worst, see_capture(after, cap))
    return worst - captured


def is_sacrifice(board: chess.Board, move: chess.Move) -> bool:
    """True when `move` voluntarily gives up a piece or the exchange: the
    opponent can win 2+ pawns' worth by capturing a piece, and some other
    legal move would have kept that material (so it is not just the least
    bad way out of a fork or of an already lost piece)."""
    given = sacrifice_value(board, move)
    if given < 2:
        return False
    return any(sacrifice_value(board, m) <= given - 2 for m in board.legal_moves if m != move)


# --------------------------------------------------------- classification ---

def classify(*, loss: float, is_best: bool, forced: bool, prev_opp_loss: float, wp_before: float, wp_after: float) -> str:
    """Label one move. All win probabilities are from the mover's side."""
    if forced:
        return "forced"
    if is_best:
        return "best"
    for limit, label in THRESHOLDS:
        if loss < limit:
            return label
    # A big loss that only gives back what the opponent just handed over,
    # without leaving the mover worse off, is a missed chance, not a blunder.
    if prev_opp_loss >= 10 and wp_before >= 60 and wp_after >= 40:
        return "miss"
    return "blunder"


# ----------------------------------------------------------------- engine ---

def find_engine() -> str:
    path = os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish")
    for candidate in (path, "/opt/homebrew/bin/stockfish", "/usr/local/bin/stockfish", "/usr/bin/stockfish"):
        if candidate and os.path.exists(candidate):
            return candidate
    raise RuntimeError("Stockfish not found. Install it (brew install stockfish) or set STOCKFISH_PATH.")


class EnginePool:
    """A few single-threaded Stockfish processes, started lazily and reused."""

    def __init__(self, size: int | None = None):
        self.size = size or max(1, min(4, (os.cpu_count() or 2) - 2))
        self._idle: queue.Queue = queue.Queue()
        self._created = 0
        self._lock = threading.Lock()
        self.name = "Stockfish"

    def _spawn(self) -> chess.engine.SimpleEngine:
        eng = chess.engine.SimpleEngine.popen_uci(find_engine(), timeout=120)
        eng.configure({"Threads": 1, "Hash": 64})
        self.name = eng.id.get("name", "Stockfish")
        return eng

    def acquire(self) -> chess.engine.SimpleEngine:
        try:
            return self._idle.get_nowait()
        except queue.Empty:
            pass
        with self._lock:
            if self._created < self.size:
                self._created += 1
                try:
                    return self._spawn()
                except Exception:
                    self._created -= 1
                    raise
        return self._idle.get()

    def release(self, eng: chess.engine.SimpleEngine, broken: bool = False) -> None:
        if broken:
            try:
                eng.close()
            except Exception:
                pass
            with self._lock:
                self._created -= 1
            return
        self._idle.put(eng)

    def analyse(self, board: chess.Board, nodes: int, root_moves=None) -> dict:
        eng = self.acquire()
        try:
            info = eng.analyse(board, chess.engine.Limit(nodes=nodes), root_moves=root_moves)
        except Exception:
            self.release(eng, broken=True)
            raise
        self.release(eng)
        return info

    def close(self) -> None:
        while True:
            try:
                self._idle.get_nowait().quit()
            except queue.Empty:
                break
            except Exception:
                pass


# ------------------------------------------------------------------ game ---

def _eval_dict(score: chess.engine.PovScore) -> dict:
    white = score.white()
    return {"cp": white.score(mate_score=MATE_CP), "mate": white.mate()}


def _terminal_eval(board: chess.Board) -> dict:
    if board.is_checkmate():
        return {"cp": -MATE_CP if board.turn == chess.WHITE else MATE_CP, "mate": 0}
    return {"cp": 0, "mate": None}


def parse_time_control(tc: str | None) -> tuple[float | None, float]:
    """'600' -> (600, 0); '120+1' -> (120, 1); daily '1/86400' -> (None, 0)."""
    if not tc or "/" in tc:
        return None, 0.0
    m = re.fullmatch(r"(\d+)(?:\+(\d+))?", tc.strip())
    if not m:
        return None, 0.0
    return float(m.group(1)), float(m.group(2) or 0)


def read_game(pgn: str) -> dict:
    """Positions and moves of a game, without any engine work."""
    game = chess.pgn.read_game(io.StringIO(pgn))
    if game is None:
        raise ValueError("Could not read the PGN")
    board = game.board()
    base, inc = parse_time_control(game.headers.get("TimeControl"))
    last_clock = {chess.WHITE: base, chess.BLACK: base}
    positions = [{"fen": board.fen()}]
    moves = []
    for ply, node in enumerate(game.mainline()):
        move = node.move
        color = board.turn
        clock = node.clock()
        spent = None
        if clock is not None and last_clock[color] is not None:
            spent = max(0.0, round(last_clock[color] - clock + inc, 1))
        if clock is not None:
            last_clock[color] = clock
        moves.append({
            "ply": ply,
            "number": board.fullmove_number,
            "color": "w" if color == chess.WHITE else "b",
            "san": board.san(move),
            "uci": move.uci(),
            "clock": clock,
            "spent": spent,
        })
        board.push(move)
        positions.append({"fen": board.fen()})
    return {"headers": dict(game.headers), "positions": positions, "moves": moves}


def _pv_san(board: chess.Board, pv, limit: int = 8) -> list[str]:
    out, b = [], board.copy(stack=False)
    for m in pv[:limit]:
        out.append(b.san(m))
        b.push(m)
    return out


def evaluate_position(board: chess.Board, pool: EnginePool, nodes: int) -> dict:
    """Engine view of one position: evaluation (White's side), principal
    variation in SAN, best move, White's win probability."""
    if board.is_game_over():
        ev, line, best = _terminal_eval(board), [], None
    else:
        info = pool.analyse(board, nodes)
        pv = info.get("pv", [])
        ev, line, best = _eval_dict(info["score"]), _pv_san(board, pv), (pv[0].uci() if pv else None)
    return {"eval": ev, "pv": line, "best_uci": best, "wp_white": round(win_pct(ev["cp"]), 1)}


def classify_move(board: chess.Board, move: chess.Move, cp_before: int, cp_after: int, best_uci: str | None,
                  prev_loss: float, pool: EnginePool, nodes: int) -> tuple[str, float]:
    """Label for `move` played on `board` and the win probability it lost.

    `cp_before` and `cp_after` are the evaluations around the move, from
    White's side; `best_uci` is the engine's move in the position before;
    `prev_loss` is what the opponent's previous move lost."""
    sign = 1 if board.turn == chess.WHITE else -1
    wp_before, wp_after = win_pct(sign * cp_before), win_pct(sign * cp_after)
    is_best = move.uci() == best_uci
    loss = 0.0 if is_best else max(0.0, wp_before - wp_after)
    cls = classify(loss=loss, is_best=is_best, forced=board.legal_moves.count() == 1, prev_opp_loss=prev_loss,
                   wp_before=wp_before, wp_after=wp_after)
    if cls == "best" and wp_after >= 45 and is_sacrifice(board, move):
        # Brilliant = a sound piece sacrifice that is the best move, and that
        # was needed: the next-best move must not already be winning easily.
        others = [m for m in board.legal_moves if m != move]
        alt = pool.analyse(board, nodes, root_moves=others)
        if sign * alt["score"].white().score(mate_score=MATE_CP) < 700:
            cls = "brilliant"
    return cls, loss


def analyse_game(pgn: str, pool: EnginePool, nodes: int, progress=None) -> dict:
    """Evaluate every position and classify every move of one game."""
    data = read_game(pgn)
    positions, moves = data["positions"], data["moves"]
    boards = [chess.Board(p["fen"]) for p in positions]
    total = len(boards)
    done = 0
    lock = threading.Lock()

    def evaluate(i: int) -> None:
        nonlocal done
        positions[i].update(evaluate_position(boards[i], pool, nodes))
        with lock:
            done += 1
            if progress:
                progress(done, total)

    with ThreadPoolExecutor(max_workers=pool.size) as ex:
        list(ex.map(evaluate, range(total)))

    summary = {c: {"accuracy": None, "counts": {k: 0 for k in CLASSES}, "moves": 0} for c in ("w", "b")}
    acc_sum = {"w": 0.0, "b": 0.0}
    prev_loss = 0.0
    for i, mv in enumerate(moves):
        best_uci = positions[i]["best_uci"]
        cls, loss = classify_move(boards[i], chess.Move.from_uci(mv["uci"]), positions[i]["eval"]["cp"],
                                  positions[i + 1]["eval"]["cp"], best_uci, prev_loss, pool, nodes)
        mv.update({
            "cls": cls,
            "loss": round(loss, 1),
            "best_uci": best_uci,
            "best_san": positions[i]["pv"][0] if positions[i]["pv"] else None,
        })
        s = summary[mv["color"]]
        s["counts"][cls] += 1
        s["moves"] += 1
        acc_sum[mv["color"]] += move_accuracy(loss)
        prev_loss = loss
    for c in ("w", "b"):
        if summary[c]["moves"]:
            summary[c]["accuracy"] = round(acc_sum[c] / summary[c]["moves"], 1)

    data["summary"] = summary
    data["engine"] = {"name": pool.name, "nodes": nodes}
    return data


# ------------------------------------------------- trying other moves ---

def legal_moves(fen: str) -> dict:
    """Every legal move of a position, with its SAN and the position it leads
    to, so the page can let the user play moves without knowing the rules."""
    board = chess.Board(fen)
    if not board.is_valid():
        raise ValueError("Not a legal position")
    moves = []
    for move in board.legal_moves:
        after = board.copy(stack=False)
        after.push(move)
        moves.append({"uci": move.uci(), "san": board.san(move), "fen": after.fen()})
    over = ("checkmate" if board.is_checkmate() else "stalemate" if board.is_stalemate()
            else "draw" if board.is_insufficient_material() else None)
    return {"moves": moves, "over": over}


def explore_move(fen: str, uci: str, cp_before: int, best_uci: str | None, prev_loss: float,
                 pool: EnginePool, nodes: int) -> dict:
    """Evaluate the position after playing `uci` in `fen` and label the move,
    exactly as a move of the game would be. `cp_before` and `best_uci` are the
    engine's view of `fen`, which the caller already has."""
    board = chess.Board(fen)
    move = chess.Move.from_uci(uci)
    if not board.is_valid() or move not in board.legal_moves:
        raise ValueError("Illegal move")
    after = board.copy(stack=False)
    after.push(move)
    out = evaluate_position(after, pool, nodes)
    cls, loss = classify_move(board, move, cp_before, out["eval"]["cp"], best_uci, prev_loss, pool, nodes)
    out.update(cls=cls, loss=round(loss, 1))
    return out
