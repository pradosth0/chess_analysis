"""Claude coach: explains the key moments of an analysed game.

The model never sees raw moves alone. It gets a digest of the Stockfish
analysis (every move with its classification, evaluation and time spent, plus
engine lines for the biggest swings), so it can spend its effort on choosing
and explaining the moments that mattered rather than on calculating.

Two ways to reach Claude:
  * "subscription": the Claude Code CLI on this machine (`claude -p`), which
    uses the Claude membership it is signed in with.
  * "api": the Anthropic API through the official SDK, with an API key.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile


MODELS = {
    "claude-haiku-5-5": {"label": "Haiku 5.5", "note": "fastest, cheapest", "input": 0.10, "output": 0.50},
    "claude-sonnet-5-5": {"label": "Sonnet 5.5", "note": "balanced", "input": 2.00, "output": 10.00},
    "claude-opus-5-5": {"label": "Opus 5.5", "note": "strongest", "input": 4.00, "output": 20.00},
}
EFFORTS = ["low", "medium", "high"]
PROVIDERS = ["subscription", "api"]
DEFAULTS = {"provider": "subscription", "model": "claude-opus-5-5", "effort": "medium"}

# Server-side refusal fallback is available on these models (not on Haiku 5.5).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"

MAX_CANDIDATES = 12

SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "description": "The story of the game in two or three sentences."},
        "moments": {
            "type": "array",
            "description": "The key moments, in game order.",
            "items": {
                "type": "object",
                "properties": {
                    "ply": {"type": "integer", "description": "The ply number of the move, from the digest."},
                    "kind": {"type": "string", "enum": ["turning_point", "missed_chance", "good_move"]},
                    "title": {"type": "string", "description": "A short headline, under eight words."},
                    "comment": {"type": "string", "description": "Two to four sentences of explanation."},
                },
                "required": ["ply", "kind", "title", "comment"],
                "additionalProperties": False,
            },
        },
        "lessons": {
            "type": "array",
            "description": "One to three takeaways the player can apply in future games.",
            "items": {"type": "string"},
        },
    },
    "required": ["summary", "moments", "lessons"],
    "additionalProperties": False,
}

SYSTEM = """You are a chess coach reviewing one game for the player who played it. The player reads your review next to a board, so each comment should make sense while they look at the position.

You are given a digest of a Stockfish analysis: every move with its classification, the evaluation after it and the time spent, then engine detail (the position, the best line, and what the move played allows) for the moves where the evaluation swung the most. Stockfish has already done the calculating. Your job is the part an engine cannot do: decide which moments actually decided this game, and explain them in words.

Choose the key moments, usually three to six. A key moment is a point where the game turned, or where it could have turned and did not: a mistake that was punished, a mistake by either side that went unpunished, a chance the player missed, or a strong move that deserves credit. Skip errors that changed nothing, for example a blunder in a position that was already lost, unless they show a habit worth pointing out. Fewer, better-chosen moments are more useful than a complete list.

For each moment, say what the move did wrong or right in concrete terms: which piece or square was the problem, what the opponent's reply threatens, what the better move was and the idea behind it. Use the engine lines given to you as the source of truth for variations, and do not invent lines beyond them. If the reason behind an engine move is not clear from the data, describe what it achieves rather than guessing at a deeper plan. Statements about the board (which piece defends a square, whether a move is the only check or the only defence) must be ones you can verify from the FEN given; when you cannot verify one, leave it out.

Write for the player's level, which is given in the digest. For a beginner, use plain words, name pieces and squares, and explain any chess term you rely on. Address the player as "you" and refer to the other side as "your opponent". Be direct and specific; skip praise that carries no information.

Finish with one to three lessons. A lesson is a habit the player can apply in their next game, tied to what happened in this one, not generic advice.

The "ply" of each moment must be the ply number of that move as listed in the digest."""


class CoachError(Exception):
    pass


# ----------------------------------------------------------------- digest ---

def _eval_str(e: dict) -> str:
    if e.get("mate") is not None:
        if e["mate"] == 0:
            return "#"
        return f"{'+' if e['mate'] > 0 else '-'}#{abs(e['mate'])}"
    return f"{e['cp'] / 100:+.1f}"


def _move_label(mv: dict) -> str:
    return f"{mv['number']}{'.' if mv['color'] == 'w' else '...'} {mv['san']}"


def _line(sans: list[str], start_ply: int, first_number: int) -> str:
    """SAN list -> '7. Qe2 Bd4 8. Ne4'. `start_ply` parity gives the side to move."""
    out = []
    for i, san in enumerate(sans):
        ply = start_ply + i
        number = first_number + (i + (start_ply % 2)) // 2
        if ply % 2 == 0:
            out.append(f"{number}. {san}")
        else:
            out.append(f"{number}... {san}" if i == 0 else san)
    return " ".join(out)


def _level(rating) -> str:
    if not isinstance(rating, int):
        return "unknown"
    if rating < 1000:
        return "beginner"
    if rating < 1400:
        return "improving club player"
    if rating < 1900:
        return "experienced club player"
    return "strong player"


def pick_candidates(data: dict) -> list[int]:
    """Indexes of the moves worth giving engine detail for: every brilliant
    move, blunder, miss and mistake, topped up with the largest remaining
    swings, capped so the digest stays small."""
    moves = data["moves"]
    scored = sorted(range(len(moves)), key=lambda i: moves[i]["loss"], reverse=True)
    chosen = [i for i in scored if moves[i]["cls"] in ("blunder", "miss", "mistake")][:MAX_CANDIDATES]
    chosen += [i for i, m in enumerate(moves) if m["cls"] == "brilliant" and i not in chosen]
    for i in scored:
        if len(chosen) >= 6:
            break
        if i not in chosen and moves[i]["loss"] >= 5:
            chosen.append(i)
    return sorted(chosen)


def build_digest(game: dict, data: dict) -> str:
    """Compact text description of an analysed game, from the user's side."""
    user = game["user_color"]
    me, opp = (game["white"], game["black"]) if user == "w" else (game["black"], game["white"])
    who = lambda color: "you" if color == user else "opp"
    outcome = {"win": "you won", "loss": "you lost", "draw": "draw"}[game["outcome"]]
    how = (me.get("result") if game["outcome"] != "win" else opp.get("result")) or ""
    summary = data["summary"]
    lines = [
        f"Game: {game.get('time_class') or 'chess'} (time control {game.get('time_control') or '?'}).",
        f"You played {'White' if user == 'w' else 'Black'}, rated {me.get('rating', '?')} ({_level(me.get('rating'))}). "
        f"Your opponent is rated {opp.get('rating', '?')}.",
        f"Result: {outcome}" + (f" ({how})." if how and how != "win" else "."),
    ]
    if game.get("opening"):
        lines.append(f"Opening: {game['opening']}.")
    lines.append(f"Accuracy: you {summary[user]['accuracy']}, opponent {summary['b' if user == 'w' else 'w']['accuracy']}.")
    lines += [
        "",
        "Evaluations are Stockfish's, in pawns from White's point of view (+ means White is better, "
        "#3 means mate in 3). 'eval' is the evaluation after the move. 'loss' is the win probability "
        "(percentage points) the move gave up compared with the engine's best move.",
        "",
        "ALL MOVES",
        "ply | move | by | class | eval | loss | seconds",
    ]
    positions, moves = data["positions"], data["moves"]
    for i, mv in enumerate(moves):
        spent = "-" if mv.get("spent") is None else f"{mv['spent']:.0f}"
        lines.append(f"{i + 1} | {_move_label(mv)} | {who(mv['color'])} | {mv['cls']} | "
                     f"{_eval_str(positions[i + 1]['eval'])} | {mv['loss']:.0f} | {spent}")
    lines += ["", "ENGINE DETAIL FOR THE BIGGEST SWINGS"]
    for i in pick_candidates(data):
        mv, before, after = moves[i], positions[i], positions[i + 1]
        lines.append(f"ply {i + 1}: {_move_label(mv)} by {who(mv['color'])}, {mv['cls']}. "
                     f"Eval {_eval_str(before['eval'])} -> {_eval_str(after['eval'])}.")
        lines.append(f"  Position before the move (FEN): {before['fen']}")
        if mv["cls"] not in ("best", "brilliant", "forced") and before.get("pv"):
            lines.append(f"  Engine's best line instead: {_line(before['pv'][:6], i, mv['number'])}")
        if after.get("pv"):
            next_number = mv["number"] + (1 if mv["color"] == "b" else 0)
            lines.append(f"  Engine's line after the move played: {_line(after['pv'][:6], i + 1, next_number)}")
    return "\n".join(lines)


# -------------------------------------------------------------- providers ---

def _usage(input_tokens: int, output_tokens: int, model: str, provider: str, cost: float | None = None) -> dict:
    price = MODELS[model]
    if cost is None:
        cost = (input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000
    return {"input_tokens": input_tokens, "output_tokens": output_tokens,
            "cost_usd": round(cost, 4), "billed": provider == "api"}


def _via_subscription(digest: str, model: str, effort: str) -> tuple[dict, dict]:
    cli = shutil.which("claude")
    if not cli:
        raise CoachError("Claude Code is not installed on this machine. Install it, or switch to an API key.")
    # Without these two, the CLI would bill an API key instead of the membership.
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    cmd = [cli, "-p", "--model", model, "--effort", effort, "--output-format", "json",
           "--json-schema", json.dumps(SCHEMA), "--system-prompt", SYSTEM,
           "--tools", "", "--safe-mode", "--no-session-persistence"]
    with tempfile.TemporaryDirectory(prefix="chess-coach-") as cwd:  # no project files or CLAUDE.md in reach
        try:
            proc = subprocess.run(cmd, input=digest, capture_output=True, text=True, timeout=600, cwd=cwd, env=env)
        except subprocess.TimeoutExpired as e:
            raise CoachError("Claude Code took too long to answer.") from e
    try:
        out = json.loads(proc.stdout)
    except ValueError as e:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        raise CoachError("Claude Code failed: " + (detail[-1] if detail else f"exit code {proc.returncode}")) from e
    if out.get("is_error") or not isinstance(out.get("structured_output"), dict):
        raise CoachError("Claude Code could not produce a review: " + str(out.get("result") or out.get("subtype") or "unknown error")[:300])
    u = out.get("usage") or {}
    tokens_in = u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0)
    return out["structured_output"], _usage(tokens_in, u.get("output_tokens", 0), model, "subscription", out.get("total_cost_usd"))


def _via_api(digest: str, model: str, effort: str, api_key: str | None) -> tuple[dict, dict]:
    import anthropic

    # With no stored key the SDK falls back to ANTHROPIC_API_KEY or an `ant auth login` profile.
    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
    params = dict(
        model=model,
        max_tokens=16000,
        system=SYSTEM,
        messages=[{"role": "user", "content": digest}],
        # Thinking is adaptive on these models; effort is the cost and depth control.
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
    )
    try:
        if model in FALLBACK_MODELS:
            # If a safety classifier declines, the API retries on a fallback model in the same call.
            response = client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **params)
        else:
            response = client.messages.create(**params)
    except anthropic.AuthenticationError as e:
        raise CoachError("The API key was rejected. Check it in the coach settings.") from e
    except anthropic.PermissionDeniedError as e:
        raise CoachError("This API key is not allowed to use that model.") from e
    except anthropic.RateLimitError as e:
        raise CoachError("Rate limited by the API. Try again in a moment.") from e
    except anthropic.APIStatusError as e:
        raise CoachError(f"The API returned an error ({e.status_code}): {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise CoachError("Could not reach the Anthropic API. Check your connection.") from e
    except anthropic.AnthropicError as e:
        raise CoachError(f"Could not call the API: {e}") from e
    except TypeError as e:  # the SDK raises this when it finds no credentials at all
        if "authentication" not in str(e):
            raise
        raise CoachError("No API key found. Add one in the coach settings, or switch to your Claude membership.") from e
    if response.stop_reason == "refusal":
        raise CoachError("The model declined to review this game.")
    if response.stop_reason == "max_tokens":
        raise CoachError("The review was cut off before it finished. Try a lower effort.")
    text = next((b.text for b in response.content if b.type == "text"), None)
    if text is None:
        raise CoachError("The model returned no review.")
    u = response.usage
    tokens_in = u.input_tokens + (u.cache_creation_input_tokens or 0) + (u.cache_read_input_tokens or 0)
    return json.loads(text), _usage(tokens_in, u.output_tokens, model, "api")


# ----------------------------------------------------------------- public ---

def review(game: dict, data: dict, settings: dict) -> dict:
    """Ask Claude for the key moments of an analysed game."""
    provider, model, effort = settings["provider"], settings["model"], settings["effort"]
    if provider not in PROVIDERS or model not in MODELS or effort not in EFFORTS:
        raise CoachError("Unknown coach settings.")
    digest = build_digest(game, data)
    if provider == "subscription":
        result, usage = _via_subscription(digest, model, effort)
    else:
        result, usage = _via_api(digest, model, effort, settings.get("api_key"))
    n = len(data["moves"])
    moments = [m for m in result.get("moments", []) if isinstance(m.get("ply"), int) and 1 <= m["ply"] <= n]
    moments.sort(key=lambda m: m["ply"])
    return {
        "summary": result.get("summary", ""),
        "moments": moments,
        "lessons": result.get("lessons", []),
        "provider": provider,
        "model": model,
        "effort": effort,
        "usage": usage,
        "engine_nodes": data["engine"]["nodes"],
    }

