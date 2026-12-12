# Chess Review

A local web app that fetches a Chess.com account's latest games, evaluates a
game with Stockfish at the press of a button, classifies every move, estimates each player's Elo from
the game, and can
ask Claude to explain the moments that decided the game.

## Run

```bash
.venv/bin/python -m server.app
```

Then open http://127.0.0.1:8765, type a Chess.com username and press
**Fetch games**. Pick a game, press **Analyse game**.

Games can also be analysed without opening them: each game not yet analysed
has an **Analyse** button in the list, which uses the depth currently selected
(and the coach, if **Include coach** is on). Analyses run one at a time on the
server; a game shows a spinner with its progress while it waits or runs, and
its accuracy as soon as it is done, whichever game is open.

**Auto-analyse new games**, at the top, analyses the games that are new since
the previous fetch, marked "new" in the list. It runs Stockfish only: the
coach is never asked automatically. The first fetch of a username has nothing
to compare with, so it analyses nothing.

First-time setup on another machine:

```bash
brew install stockfish
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Keyboard: `←` `→` step through moves, `Home` / `End` jump, `F` flips the
board, `B` toggles **Show best**, `Esc` leaves an alternative line. While it is on, every position shows two
arrows: green for the best move instead of the one just played (when the move
played was not the best), blue for the best next move.

## Trying other moves

At any position of a review you can play a different move on the board: click
a piece and then a square, or drag it. Legal squares are marked, and a pawn
reaching the last rank asks which piece it becomes. You play both sides, as
deep as you like.

- Playing anything other than the game's move starts an alternative line. The
  board gets a violet outline, and the moves tried are listed above the move
  comment. Playing the game's own move just steps forward.
- On an analysed game, Stockfish evaluates each new position at the depth the
  game was analysed with, so the eval bar, the move's classification, the
  comment and the **Show best** arrows work exactly as for the game's moves.
  Lines have their own engine and are answered while a game is being analysed.
- **Previous** takes back the last alternative move, until you are back on the
  real move the line started from. **Next** does nothing inside a line.
  **Back to game**, `Esc`, `Home` / `End`, or a click on a move or on the graph
  leave the line.
- Lines are not saved and change nothing in the stored analysis, accuracy,
  estimated Elo or coach review.

## How moves are classified

Each position is searched by Stockfish (Fast 50k / Standard 150k / Deep 500k
nodes). Evaluations are converted to a win probability, and a move is judged by
how many percentage points of win probability it gives up compared with the
engine's best move.

| Label | Rule |
|---|---|
| Brilliant | The best move, and a piece or exchange sacrifice (see below) |
| Best | The engine's first choice |
| Excellent | Loses less than 2 points |
| Good | Loses less than 5 |
| Inaccuracy | Loses less than 10 |
| Mistake | Loses less than 20 |
| Blunder | Loses 20 or more |
| Miss | Loses 10 or more, but only by failing to punish the opponent's mistake: the mover is not left worse off |
| Forced | The only legal move |

A move counts as a **sacrifice** when it lets the opponent win at least two
pawns' worth of material by capturing a piece (pawn sacrifices do not count),
and another legal move would have kept that material. Even trades and the
least bad way out of a fork are therefore not sacrifices. For Brilliant the
mover must also not be worse after the move, and the next-best move must not
already be winning easily (under +7).

Accuracy is the average per-move score, 100 for no loss, falling off
exponentially with the win probability lost.

## Estimated Elo

After a game is analysed, each player's tile shows an **estimated Elo** and a
range next to the accuracy. A model reads how the game was played and
answers "what rating usually plays a game like this?". It never looks at the
players' actual ratings (Chess.com's own game rating is reported to lean on
them).

The model is a gradient-boosted regressor over 250 features: about 130
describing one player's game, the same ones for the opponent (the two players
of a game are nearly always close in rating), and a few about the game itself.
Among them:

- accuracy overall and per phase (opening, middlegame, endgame)
- blunder, mistake and inaccuracy rates, average centipawn loss, and the shape
  of the errors (median, 90th percentile, longest run of clean moves)
- how often the move played was the engine's first choice, above all in
  positions with many legal moves where the best move is neither a capture nor
  a check
- quality by situation: when the best move was forcing or quiet, when ahead,
  behind or level, and by the piece that was moved
- tactical awareness: pieces left hanging, free material not taken, mates
  missed or allowed
- how long the game stayed balanced, how lopsided it was at moves 10, 20 and
  30, the move of the first real error, whether the opponent's blunders were
  punished
- the kind of positions reached: number of legal moves, captures available,
  loose pieces on each side, material left
- opening habits: castling and when, early queen moves, minor pieces developed
- clock use: share of the clock spent, how uneven the thinking times were,
  fast moves, long thinks, time spent in the opening, time left
- time control, game length, result, and how the game ended (how long a lost
  position was played on, the evaluation when resigning)

The strongest single signals are opening accuracy, the average loss while the
game was still balanced, and agreement with the engine in complicated quiet
positions. Opening names, ECO codes and the first moves themselves were tried
and add nothing once move quality is known.

It was trained on rated Chess.com games sampled evenly across ratings, from
under 500 to over 2300, in rapid, blitz and bullet, each analysed by the same
Stockfish pipeline at 50k nodes.

One game says little about a player, so read the number as a description of
the game, not a measurement of the player:

- the range shown is where about half of the players who produce such a game
  are rated; the other half are outside it
- rapid and blitz are about equally reliable, bullet much less so
- estimates lean toward the middle of the training range (about 1400): a
  typical 500 is estimated a few hundred points high, a typical 2300 low
- games under 10 moves each get no estimate

The cross-validated errors of the current model are stored in
`server/elo_model.json` under `info`.

To retrain with more games (scikit-learn is needed for training only):

```bash
.venv/bin/pip install scikit-learn
```

```bash
.venv/bin/python -m tools.elo.collect
```

```bash
.venv/bin/python -m tools.elo.analyse --minutes 60
```

```bash
.venv/bin/python -m tools.elo.train
```

`collect` samples players through the Chess.com public API and appends to
`data/elo/games.jsonl`; `analyse` is resumable; `train` prints the errors and
rewrites `server/elo_model.json`, which the running app picks up.

## Coach (Claude)

Turn on **Include coach** next to **Analyse game** and the coach review is
requested as soon as the analysis is done; the Coach tab opens when it
arrives. For a game already analysed, the **Coach** tab has an **Explain key
moments** button. Claude does not comment on every move. It receives a digest of the
Stockfish analysis (every move with its classification, evaluation, win
probability lost and time spent, plus the position and engine lines for the
biggest swings, about 2,500 tokens for a 40-move game) and returns a short
summary, three to six key moments including missed chances, and one to three
lessons. Key moments are marked with a diamond in the move list, and clicking
one jumps to the move. Player names are not sent: the digest says "you" and
"opp".

The gear button next to **Include coach** opens the settings, which choose how
Claude is reached and what it costs:

- **Claude membership**: runs the Claude Code CLI (`claude -p`) already signed
  in on this computer, with tools disabled, from an empty temporary folder.
  Reviews count toward the plan's usage limits; nothing is billed separately.
- **API key**: calls the Anthropic API through the official SDK and is billed
  per use. Paste a key in Settings (kept in `data/config.json`, readable only by
  your user, never sent back to the browser), or start the server with
  `ANTHROPIC_API_KEY` set, or sign in with `ant auth login`. For Opus and Sonnet
  the request opts in to the API's server-side fallback, so a request declined
  by a safety filter is retried on another model instead of failing.
- **Model**: Haiku 5.5 (cheapest), Sonnet 5.5, or Opus 5.5 (default).
- **Effort**: low, medium (default) or high. Higher effort thinks longer and
  uses more output tokens.

Each review shows the tokens it used and what it cost, or would have cost at
API prices. As a guide, one review of a 40-move game is around 6k tokens in and
2k out: about $0.09 on Opus 5.5 at medium effort and well under a cent on
Haiku 5.5.

Reviews are cached in `data/commentary/`; **Regenerate** replaces one.

## Layout

- `server/chesscom.py`: Chess.com public API client
- `server/analysis.py`: engine pool, evaluation, classification
- `server/elo.py`, `server/elo_model.json`: Elo estimate features and the trained model
- `tools/elo/`: scripts that collect games, analyse them and train the model
- `server/commentary.py`: game digest, coach prompt, the two Claude providers
- `server/app.py`: HTTP server and JSON API, bound to 127.0.0.1 only
- `static/`: the interface (no build step, no external assets)
- `data/`: cached games, analyses, reviews and coach settings (safe to delete;
  deleting `config.json` forgets a saved API key)
- `tests/`: `.venv/bin/python -m unittest discover tests`
