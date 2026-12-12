"""Train the Elo estimator and export it to server/elo_model.json.

    .venv/bin/python -m tools.elo.train

Needs scikit-learn (training only; the app reads the exported JSON with no
extra dependency). Everything reported is cross-validated, with both players
of a game always kept on the same side of each split.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from server import analysis, elo
from tools.elo.collect import EDGES, bin_of

ROOT = Path(__file__).resolve().parents[2]
GAMES = ROOT / "data" / "elo" / "games.jsonl"
ANALYSES = ROOT / "data" / "elo" / "analysis"
PARAMS = dict(loss="huber", n_estimators=500, learning_rate=0.03, max_depth=3, subsample=0.7,
              min_samples_leaf=20, max_features=0.4, random_state=0)
BLENDS = (1.0, 0.85, 0.7)   # candidate weights of a player's own estimate against the opponent's
MAX_STRETCH = 1.3     # how far to undo the pull toward the middle (see calibrate)
CLIP = (100, 3000)
CLASSES = ("rapid", "blitz", "bullet")


def load():
    """Feature rows, ratings, game ids and time classes; two consecutive rows per game."""
    games = {g["id"]: g for g in map(json.loads, GAMES.read_text().splitlines())}
    X, y, groups, tcs, names = [], [], [], [], None
    for path in sorted(ANALYSES.glob("*.json")):
        game = games.get(path.stem)
        data = json.loads(path.read_text())
        if not game or len(data["moves"]) < elo.MIN_PLIES:
            continue
        feats = elo.game_features(data, game)
        names = names or list(feats["w"])
        for c, side in (("w", "white"), ("b", "black")):
            X.append([float(feats[c][n]) for n in names])
            y.append(game[side]["rating"])
            groups.append(path.stem)
            tcs.append(game["time_class"])
    return np.array(X), np.array(y, dtype=float), np.array(groups), np.array(tcs), names


def blend(pred: np.ndarray, own: float) -> np.ndarray:
    other = pred.reshape(-1, 2)[:, ::-1].reshape(-1)
    return own * pred + (1 - own) * other


def calibrate(pred: np.ndarray, y: np.ndarray) -> dict:
    """One game is a noisy sample, so the raw model pulls every estimate toward
    the middle of the training range (a 600 gets ~900, a 2200 gets ~1900).
    Stretching the estimate about the point where it is already right undoes
    that pull, at the price of bigger swings from game to game. Undoing it
    fully (about 1.6x for rapid, over 2x for blitz and bullet) made one
    player's estimates range over 1,500 points, so the stretch is capped: the
    estimates of a player far from the pivot still lean toward it a little."""
    slope, intercept = np.polyfit(y, pred, 1)
    pivot = intercept / (1 - slope)
    stretch = min(1 / slope, MAX_STRETCH)
    est = np.clip(pivot + stretch * (pred - pivot), *CLIP)
    return {"pivot": round(float(pivot)), "stretch": round(float(stretch), 3),
            "half_width": round(float(np.median(np.abs(est - y))))}


def apply(cal: dict, pred: np.ndarray) -> np.ndarray:
    return np.clip(cal["pivot"] + cal["stretch"] * (pred - cal["pivot"]), *CLIP)


def export(model, X) -> dict:
    trees = []
    for est in model.estimators_[:, 0]:
        t = est.tree_
        trees.append({
            "f": [int(f) if f >= 0 else -1 for f in t.feature],
            "t": [float(v) for v in t.threshold],
            "l": [int(v) for v in t.children_left],
            "r": [int(v) for v in t.children_right],
            "v": [round(float(v), 2) for v in t.value[:, 0, 0]],
        })
    part = {"init": 0.0, "lr": model.learning_rate, "trees": trees}
    part["init"] = round(float(model.predict(X[:1])[0] - elo._predict(part, list(X[0]))), 2)
    return part


def label(b: int) -> str:
    return f"<{EDGES[0]}" if b == 0 else (f"{EDGES[-1]}+" if b == len(EDGES) else f"{EDGES[b - 1]}-{EDGES[b] - 1}")


def main() -> None:
    X, y, groups, tcs, names = load()
    n_games = len(set(groups))
    print(f"{len(y)} player samples from {n_games} games, {len(names)} features")
    print("games per time class:", {t: int((tcs == t).sum() // 2) for t in CLASSES})

    raw = np.zeros(len(y))
    for train, test in GroupKFold(n_splits=5).split(X, y, groups):
        raw[test] = GradientBoostingRegressor(**PARAMS).fit(X[train], y[train]).predict(X[test])
    errors = {b: float(np.abs(blend(raw, b) - y).mean()) for b in BLENDS}
    own = min(errors, key=errors.get)
    print("error by own-estimate weight:", {b: round(e) for b, e in errors.items()}, "-> using", own)
    pred = blend(raw, own)
    cal = {t: calibrate(pred[tcs == t], y[tcs == t]) for t in CLASSES}
    est = np.zeros(len(y))
    for t in CLASSES:
        est[tcs == t] = apply(cal[t], pred[tcs == t])
    err = np.abs(est - y)

    print("\ncross-validated, 5 folds split by game:")
    print("  time class  games  correlation  raw model error  final error (mean / median)  stretch  pivot")
    cv = {}
    for t in CLASSES:
        m = tcs == t
        cv[t] = {"games": int(m.sum() // 2), "correlation": round(float(np.corrcoef(pred[m], y[m])[0, 1]), 3),
                 "raw_mae": round(float(np.abs(pred[m] - y[m]).mean())), "mae": round(float(err[m].mean())),
                 "median_error": round(float(np.median(err[m])))}
        print(f"  {t:10s} {cv[t]['games']:6d} {cv[t]['correlation']:12.2f} {cv[t]['raw_mae']:16d} "
              f"{cv[t]['mae']:14d} / {cv[t]['median_error']:<10d} {cal[t]['stretch']:7.2f} {cal[t]['pivot']:6d}")
    print(f"  always guessing the median rating would be off by {np.abs(np.median(y) - y).mean():.0f} on average")
    bins = np.array([bin_of(v) for v in y])
    print("\n  mean estimate by actual rating (n players):")
    print("  " + "actual".rjust(10) + "".join(t.rjust(18) for t in CLASSES))
    for b in range(len(EDGES) + 1):
        cells = []
        for t in CLASSES:
            m = (bins == b) & (tcs == t)
            cells.append(f"{est[m].mean():6.0f} ({m.sum():3d})".rjust(18) if m.sum() else "-".rjust(18))
        print("  " + label(b).rjust(10) + "".join(cells))

    final = GradientBoostingRegressor(**PARAMS).fit(X, y)
    order = np.argsort(final.feature_importances_)[::-1]
    print("\nmost used features:", ", ".join(f"{names[i]} {final.feature_importances_[i]:.1%}" for i in order[:20]))
    model = {
        "features": names, "model": export(final, X), "blend": own, "calibration": cal, "clip": list(CLIP),
        "info": {"games": n_games, "samples": len(y), "nodes": analysis.DEPTHS["fast"],
                 "trained": time.strftime("%Y-%m-%d"), "range": "half of players fall inside", "cv": cv},
    }
    elo.MODEL_FILE.write_text(json.dumps(model, separators=(",", ":")))
    check = max(abs(elo._predict(model["model"], list(x)) - p) for x, p in zip(X[:200], final.predict(X[:200])))
    print(f"\nwrote {elo.MODEL_FILE.name} ({elo.MODEL_FILE.stat().st_size // 1024} KB); "
          f"exported model differs from scikit-learn by at most {check:.2f} Elo")


if __name__ == "__main__":
    main()
