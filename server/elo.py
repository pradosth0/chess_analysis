"""Estimated Elo of each player from one analysed game.

A gradient-boosted model, trained on Chess.com games of known rating (see
tools/elo/), reads how the game was played and predicts the rating of a player
who plays like that, with a likely range. It never sees the players' actual
ratings. One game says little about a player, so the range is wide.

The features here are computed from the analysis the app already stores, and
the same function is used for training and for the app.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import chess

from .analysis import move_accuracy, parse_time_control, sacrifice_value, see_capture

MODEL_FILE = Path(__file__).with_name("elo_model.json")
MIN_PLIES = 20          # too little play to judge below this
DRAWS = {"agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient"}
MINOR_HOME = {"w": {"b1", "g1", "c1", "f1"}, "b": {"b8", "g8", "c8", "f8"}}
VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
PIECES = ((chess.PAWN, "pawn"), (chess.KNIGHT, "knight"), (chess.BISHOP, "bishop"),
          (chess.ROOK, "rook"), (chess.QUEEN, "queen"), (chess.KING, "king"))
CENTER = (chess.D4, chess.E4, chess.D5, chess.E5)
CLOCK_KEYS = ("spent_share", "spent_cv", "instant_share", "think_share", "clock_left", "open_spent", "err_spent_ratio",
              "spent_loss_corr", "low_clock_share", "min_clock", "max_spent", "spent_p50", "spent_p90", "t10", "t20",
              "spent_mid", "spent_late", "first_think", "premove_share", "fast_abs_share", "trend", "spent_abs",
              "total_time", "crit_ratio", "spent_legal_corr")
# Per-player features that are fixed by the result, so the opponent's copy adds nothing.
NOT_MIRRORED = {"score", "end_mate", "end_resign", "end_time", "blown"}


def _mean(xs, default=0.0):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else default


def _rate(flags, default=0.0):
    flags = list(flags)
    return sum(flags) / len(flags) if flags else default


def _pct(xs, q):
    """Percentile with linear interpolation."""
    xs = sorted(xs)
    if not xs:
        return 0.0
    pos = (len(xs) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _corr(a, b):
    if len(a) <= 3:
        return 0.0
    sa, sb = statistics.pstdev(a), statistics.pstdev(b)
    if sa == 0 or sb == 0:
        return 0.0
    ma, mb = _mean(a), _mean(b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (len(a) * sa * sb)


def _cp(pos: dict) -> int:
    return max(-1000, min(1000, pos["eval"]["cp"]))


def _minor_major_count(fen: str) -> int:
    return sum(ch in "nbrqNBRQ" for ch in fen.split(" ", 1)[0])


def _move_rows(data: dict, boards: list[chess.Board], color: str) -> list[dict]:
    """One record per move of `color`: what was played, how good it was, and
    what the position offered."""
    positions, moves = data["positions"], data["moves"]
    sign = 1 if color == "w" else -1
    rows = []
    for i, mv in enumerate(moves):
        if mv["color"] != color:
            continue
        board = boards[i]
        me = board.turn
        move = chess.Move.from_uci(mv["uci"])
        prev = moves[i - 1] if i else None
        best = chess.Move.from_uci(mv["best_uci"]) if mv.get("best_uci") else None
        is_best = mv["uci"] == mv.get("best_uci")
        wp = positions[i]["wp_white"] if color == "w" else 100 - positions[i]["wp_white"]
        cp_loss = 0 if is_best else max(0, sign * _cp(positions[i]) - sign * _cp(positions[i + 1]))
        recapture = bool(prev and "x" in mv["san"] and "x" in prev["san"] and mv["uci"][2:4] == prev["uci"][2:4])
        legal = list(board.legal_moves)
        captures = [m for m in legal if board.is_capture(m)]
        mate_before, mate_after = positions[i]["eval"].get("mate"), positions[i + 1]["eval"].get("mate")
        pieces = board.piece_map()
        loose = loose_opp = space = material = 0
        for sq, p in pieces.items():
            material += VALUE[p.piece_type]
            if p.color == me and (chess.square_rank(sq) >= 4) == (me == chess.WHITE):
                space += 1
            if p.piece_type in (chess.PAWN, chess.KING):
                continue
            if board.is_attacked_by(not p.color, sq) and not board.is_attacked_by(p.color, sq):
                if p.color == me:
                    loose += 1
                else:
                    loose_opp += 1
        phase_pieces = _minor_major_count(positions[i]["fen"])
        rows.append({
            "n": mv["number"], "san": mv["san"], "uci": mv["uci"], "loss": mv["loss"], "cp_loss": min(cp_loss, 500),
            "wp": wp, "spent": mv.get("spent"), "clock": mv.get("clock"), "is_best": is_best,
            "phase": "open" if mv["number"] <= 10 else ("end" if phase_pieces <= 6 else "mid"),
            "easy": recapture or mv["cls"] == "forced" or mv["number"] <= 8,
            "after_gift": bool(prev and prev["loss"] >= 20),
            "legal": len(legal), "piece": board.piece_type_at(move.from_square),
            "capture": board.is_capture(move), "check": board.gives_check(move),
            # Is the engine's move a capture or a check (easier to spot) or a quiet move?
            "best_forcing": bool(best and best in legal and (board.is_capture(best) or board.gives_check(best))),
            # Material the move leaves for the opponent to win, and material that was there to be won.
            "hung": sacrifice_value(board, move),
            "avail": max((see_capture(board, m) for m in captures), default=0),
            "took": see_capture(board, move) if board.is_capture(move) else 0,
            "own_mate_before": mate_before is not None and mate_before * sign > 0,
            "own_mate1": mate_before is not None and mate_before * sign == 1,
            "own_mate_after": (mate_after is not None and mate_after * sign > 0)
                              or (mate_after == 0 and boards[i + 1].is_checkmate()),
            "opp_mate_before": mate_before is not None and mate_before * sign < 0,
            "opp_mate_after": mate_after is not None and mate_after * sign < 0,
            "ncaps": len(captures), "nchecks": sum(board.gives_check(m) for m in legal),
            "loose": loose, "loose_opp": loose_opp, "space": space, "material": material,
            "center": sum(1 for sq in CENTER if (p := pieces.get(sq)) and p.color == me and p.piece_type == chess.PAWN),
            "abs_cp": min(1000, abs(positions[i]["eval"]["cp"])),
        })
    return rows


def _quality(rows: list[dict], color: str) -> dict:
    loss = [r["loss"] for r in rows]
    n = max(len(rows), 1)
    acc = [move_accuracy(x) for x in loss]
    overall = _mean(acc, 50.0)
    lm = _mean(loss)
    clean = _rate(x < 2 for x in loss)

    def phase_acc(name):
        xs = [a for a, r in zip(acc, rows) if r["phase"] == name]
        return _mean(xs) if len(xs) >= 3 else overall

    hard = [r for r in rows if not r["easy"]]
    balanced = [r for r in rows if 20 <= r["wp"] <= 80]
    first10 = [r for r in rows if r["n"] <= 10]
    castle = next((r["n"] for r in rows if r["san"].startswith("O-O")), None)
    errors = [r["n"] for r in rows if r["loss"] >= 10]
    gifts = [r for r in rows if r["after_gift"]]
    f = {
        "moves": len(rows),
        "acc": overall, "acc_open": phase_acc("open"), "acc_mid": phase_acc("mid"), "acc_end": phase_acc("end"),
        "end_share": _rate(r["phase"] == "end" for r in rows),
        "loss_mean": lm, "loss_std": statistics.pstdev(loss) if len(loss) > 1 else 0.0, "loss_max": max(loss, default=0.0),
        "acpl": _mean(r["cp_loss"] for r in rows),
        "blunder_rate": _rate(x >= 20 for x in loss), "mistake_rate": _rate(10 <= x < 20 for x in loss),
        "inacc_rate": _rate(5 <= x < 10 for x in loss), "clean_rate": clean,
        "hard_clean_rate": _rate((r["loss"] < 2 for r in hard), clean),
        "hard_loss_mean": _mean((r["loss"] for r in hard), lm),
        "bal_loss_mean": _mean((r["loss"] for r in balanced), lm),
        "bal_share": _rate(20 <= r["wp"] <= 80 for r in rows),
        "first_error": errors[0] if errors else (rows[-1]["n"] + 1 if rows else 0),
        "punish_rate": _rate((r["loss"] < 10 for r in gifts), 0.5),
        "castled": 1.0 if castle else 0.0, "castle_move": castle or 40,
        "queen_early": sum(r["san"].startswith("Q") for r in first10),
        "minors_out": len({r["uci"][:2] for r in first10} & MINOR_HOME[color]),
        "rook_pawn_early": sum(r["san"][0] in "ah" for r in first10),
        "check_rate": _rate(r["san"][-1] in "+#" for r in rows),
        "capture_rate": _rate("x" in r["san"] for r in rows),
        "best_adv": max((r["wp"] for r in rows), default=50.0),
    }

    # Tactical awareness: pieces left hanging, free material not taken, mates missed or allowed.
    hung = [r for r in rows if r["hung"] >= 2 and r["loss"] >= 5]
    free = [r for r in rows if r["avail"] >= 2]
    f.update({
        "hung_rate": len(hung) / n,
        "hung_any_rate": _rate(r["hung"] >= 2 for r in rows),
        "hung_value": _mean(min(r["hung"], 9) for r in hung),
        "free_avail_rate": len(free) / n,
        "free_taken_rate": _rate((r["took"] >= r["avail"] - 1 for r in free), 0.75),
        "free_missed_rate": sum(r["took"] < r["avail"] - 1 and r["loss"] >= 5 for r in free) / n,
        "mate_missed": sum(r["own_mate_before"] and not r["own_mate_after"] for r in rows),
        "mate1_missed": sum(r["own_mate1"] and not r["own_mate_after"] for r in rows),
        "mate_allowed": sum(r["opp_mate_after"] and not r["opp_mate_before"] for r in rows),
        "bad_check_rate": _rate(r["check"] and r["loss"] >= 5 for r in rows),
    })

    # Quality by difficulty and by situation.
    forcing = [r for r in rows if r["best_forcing"]]
    quiet = [r for r in rows if not r["best_forcing"]]
    winning = [r["loss"] for r in rows if r["wp"] >= 80]
    losing = [r["loss"] for r in rows if r["wp"] <= 20]
    streak = longest = 0
    for x in loss:
        streak = streak + 1 if x < 2 else 0
        longest = max(longest, streak)
    f.update({
        "forcing_share": len(forcing) / n,
        "found_forcing": _rate((r["loss"] < 2 for r in forcing), clean),
        "found_quiet": _rate((r["loss"] < 2 for r in quiet), clean),
        "loss_forcing": _mean((r["loss"] for r in forcing), lm),
        "loss_quiet": _mean((r["loss"] for r in quiet), lm),
        "mobility": _mean((r["legal"] for r in rows), 30),
        "loss_win": _mean(winning, lm), "loss_lose": _mean(losing, lm),
        "loss_even": _mean((r["loss"] for r in rows if 35 <= r["wp"] <= 65), lm),
        "share_win": len(winning) / n, "share_lose": len(losing) / n,
        "clean_streak": longest / n, "clean_streak_abs": longest,
        "loss_p50": _pct(loss, 50), "loss_p75": _pct(loss, 75), "loss_p90": _pct(loss, 90),
        "loss_log": _mean(math.log1p(x) for x in loss),
    })
    for piece, name in PIECES:
        sub = [r["loss"] for r in rows if r["piece"] == piece]
        f[f"loss_{name}"] = _mean(sub, lm)
        f[f"share_{name}"] = len(sub) / n

    # What kind of positions the player had.
    def at(move_number, key):
        return next((r[key] for r in rows if r["n"] >= move_number), rows[-1][key] if rows else 0)

    f.update({
        "tension": _mean(r["ncaps"] for r in rows), "checks_avail": _mean(r["nchecks"] for r in rows),
        "loose": _mean(r["loose"] for r in rows), "loose_opp": _mean(r["loose_opp"] for r in rows),
        "space": _mean(r["space"] for r in rows),
        "center": _mean(r["center"] for r in rows if 5 <= r["n"] <= 15),
        "mobility_open": _mean((r["legal"] for r in rows if r["n"] <= 12), 30),
        "mobility_mid": _mean((r["legal"] for r in rows if 12 < r["n"] <= 30), 30),
    })
    for k in (10, 20, 30):
        f[f"material{k}"] = at(k, "material")
        f[f"abs_cp{k}"] = at(k, "abs_cp")

    # How often the move played was the engine's first choice.
    best_rate = _rate(r["is_best"] for r in rows)
    f.update({
        "best_rate": best_rate,
        "best_quiet": _rate((r["is_best"] for r in quiet), best_rate),
        "best_open": _rate((r["is_best"] for r in rows if r["n"] <= 10), best_rate),
        "best_late": _rate((r["is_best"] for r in rows if r["n"] > 10), best_rate),
        "best_hard": _rate((r["is_best"] for r in rows if r["legal"] >= 30 and not r["best_forcing"]), best_rate),
        "lost_moves": _rate(r["wp"] <= 5 for r in rows), "won_moves": _rate(r["wp"] >= 95 for r in rows),
        "lost_moves_abs": sum(r["wp"] <= 5 for r in rows),
    })
    return f


def _clock(rows: list[dict], base: float | None) -> dict:
    timed = [r for r in rows if r["spent"] is not None]
    if not timed or not base:
        return {"has_clock": 0.0, **{k: -1.0 for k in CLOCK_KEYS}}
    spent = [r["spent"] for r in timed]
    m = _mean(spent)
    clocks = [r["clock"] for r in rows if r["clock"] is not None]
    last = clocks[-1] if clocks else base
    errors = [r["spent"] for r in timed if r["loss"] >= 10]
    critical = [r["spent"] for r in timed if 30 <= r["wp"] <= 70]
    half = len(spent) // 2
    median = statistics.median(spent)
    return {
        "has_clock": 1.0,
        "spent_share": m / base,
        "spent_cv": (statistics.pstdev(spent) / m) if m > 0 and len(spent) > 1 else 0.0,
        "instant_share": _rate(s <= base * 0.005 for s in spent),
        "think_share": _rate(s >= base * 0.05 for s in spent),
        "clock_left": min(1.5, last / base),
        "open_spent": _mean((r["spent"] for r in timed if r["n"] <= 8), m) / base,
        "err_spent_ratio": (_mean(errors) / m) if errors and m > 0 else 1.0,
        "spent_loss_corr": _corr(spent, [r["loss"] for r in timed]),
        "low_clock_share": _rate(c < 0.1 * base for c in clocks),
        "min_clock": min(clocks) / base if clocks else 1.0,
        "max_spent": max(spent) / base,
        "spent_p50": median / base, "spent_p90": _pct(spent, 90) / base,
        "t10": sum(r["spent"] for r in timed if r["n"] <= 10) / base,
        "t20": sum(r["spent"] for r in timed if r["n"] <= 20) / base,
        "spent_mid": _mean((r["spent"] for r in timed if 10 < r["n"] <= 25), m) / base,
        "spent_late": _mean((r["spent"] for r in timed if r["n"] > 25), m) / base,
        "first_think": next((r["n"] for r in timed if r["spent"] >= max(3 * median, 0.02 * base)), 60),
        "premove_share": _rate(s <= 0.3 for s in spent),
        "fast_abs_share": _rate(s <= 2 for s in spent),
        "trend": (_mean(spent[half:]) / _mean(spent[:half])) if half and _mean(spent[:half]) > 0 else 1.0,
        "spent_abs": m, "total_time": sum(spent),
        "crit_ratio": (_mean(critical) / m) if critical and m > 0 else 1.0,
        "spent_legal_corr": _corr(spent, [r["legal"] for r in timed]),
    }


def game_features(data: dict, game: dict) -> dict[str, dict[str, float]]:
    """Feature dict for White ("w") and Black ("b").

    `game` needs time_class, time_control, and white/black {"result"}.
    """
    positions = data["positions"]
    boards = [chess.Board(p["fen"]) for p in positions]
    wps = [p["wp_white"] for p in positions]
    state, swings = 0, 0
    for w in wps:
        now = 1 if w >= 70 else (-1 if w <= 30 else 0)
        if now and state and now != state:
            swings += 1
        state = now or state
    base, inc = parse_time_control(game.get("time_control"))
    tc = game.get("time_class")
    final = boards[-1]
    material = {col: sum(VALUE[p.piece_type] for p in final.piece_map().values() if p.color == col)
                for col in (chess.WHITE, chess.BLACK)}
    shared = {
        "plies": len(data["moves"]),
        "volatility": _mean(abs(b - a) for a, b in zip(wps, wps[1:])),
        "swings": swings,
        "tc_rapid": float(tc == "rapid"), "tc_blitz": float(tc == "blitz"), "tc_bullet": float(tc == "bullet"),
        "base_log": math.log10(base) if base else -1.0,
        "increment": inc or 0.0,
        "material_total_end": material[chess.WHITE] + material[chess.BLACK],
    }
    side = {}
    for c in "wb":
        rows = _move_rows(data, boards, c)
        f = _quality(rows, c)
        f.update(_clock(rows, base))
        me = chess.WHITE if c == "w" else chess.BLACK
        own = game["white" if c == "w" else "black"].get("result")
        other = game["black" if c == "w" else "white"].get("result")
        score = 1.0 if own == "win" else (0.5 if own in DRAWS else 0.0)
        ending = own if own != "win" else other
        final_wp = wps[-1] if c == "w" else 100 - wps[-1]
        f.update({
            "score": score,
            "end_mate": float(ending == "checkmated"),
            "end_resign": float(ending == "resigned"),
            "end_time": float(ending in ("timeout", "abandoned")),
            "blown": float(f["best_adv"] >= 90 and score < 1),
            "final_wp": final_wp,
            "resign_wp": final_wp if own == "resigned" else -1.0,
            "material_end": material[me] - material[not me],
        })
        side[c] = f
    out = {}
    for c, o in (("w", "b"), ("b", "w")):
        f = dict(shared)
        f.update(side[c])
        # The two players of a game are nearly always close in rating, so how
        # the opponent played is evidence about this player too.
        f.update({"opp_" + k: v for k, v in side[o].items() if k not in NOT_MIRRORED})
        out[c] = f
    return out


# ------------------------------------------------------------------ model ---

_loaded: dict = {"mtime": None, "model": None}


def load_model() -> dict | None:
    """The exported model, re-read when the file changes (after a retrain)."""
    try:
        mtime = MODEL_FILE.stat().st_mtime
        if _loaded["mtime"] != mtime:
            _loaded.update(mtime=mtime, model=json.loads(MODEL_FILE.read_text()))
        return _loaded["model"]
    except (OSError, ValueError):
        return None


def _predict(part: dict, x: list[float]) -> float:
    total = part["init"]
    for tree in part["trees"]:
        node = 0
        feat, thr, left, right, val = tree["f"], tree["t"], tree["l"], tree["r"], tree["v"]
        while feat[node] >= 0:
            node = left[node] if x[feat[node]] <= thr[node] else right[node]
        total += part["lr"] * val[node]
    return total


def estimate(data: dict, game: dict) -> dict | None:
    """{"w": {"elo", "low", "high"}, "b": {...}}, or None when it cannot be judged."""
    model = load_model()
    if not model or len(data.get("moves", [])) < MIN_PLIES or "summary" not in data:
        return None
    feats = game_features(data, game)
    raw = {c: _predict(model["model"], [float(feats[c][name]) for name in model["features"]]) for c in "wb"}
    own = model["blend"]
    cal = model["calibration"].get(game.get("time_class")) or model["calibration"]["rapid"]
    lo, hi = model["clip"]
    out = {}
    for c, o in (("w", "b"), ("b", "w")):
        blended = own * raw[c] + (1 - own) * raw[o]
        # A model trained on noisy single games pulls every estimate toward the
        # middle of its training range; stretching about the pivot undoes part
        # of that (see tools/elo/train.py).
        mid = cal["pivot"] + cal["stretch"] * (blended - cal["pivot"])
        tidy = lambda v: int(round(max(lo, min(hi, v)) / 10) * 10)
        out[c] = {"elo": tidy(mid), "low": tidy(mid - cal["half_width"]), "high": tidy(mid + cal["half_width"])}
    return out
