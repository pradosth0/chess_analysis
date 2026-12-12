"use strict";

const CLASSES = {
  brilliant:  { label: "Brilliant",  glyph: "!!", text: "is brilliant: a sound sacrifice and the best move." },
  best:       { label: "Best",       glyph: "★",  text: "is the best move." },
  excellent:  { label: "Excellent",  glyph: "✓",  text: "is excellent." },
  good:       { label: "Good",       glyph: "•",  text: "is good." },
  inaccuracy: { label: "Inaccuracy", glyph: "?!", text: "is an inaccuracy." },
  mistake:    { label: "Mistake",    glyph: "?",  text: "is a mistake." },
  miss:       { label: "Miss",       glyph: "✕",  text: "misses a chance to punish the last move." },
  blunder:    { label: "Blunder",    glyph: "??", text: "is a blunder." },
  forced:     { label: "Forced",     glyph: "→",  text: "is the only legal move." },
};
const CLASS_ORDER = ["brilliant", "best", "excellent", "good", "inaccuracy", "mistake", "miss", "blunder", "forced"];
const GRAPH_MARKS = new Set(["brilliant", "mistake", "miss", "blunder"]);
const LIGHT_INK = new Set(["miss", "blunder"]);
const GLYPHS = { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" };

const KIND_LABEL = { turning_point: "Turning point", missed_chance: "Missed chance", good_move: "Good move" };
const EFFORT_LABEL = { low: "Low: quickest and cheapest", medium: "Medium", high: "High: most thorough, uses more" };

const state = { username: "", games: [], gameId: null, game: null, data: null, ply: 0, flipped: false, showBest: localStorage.getItem("chess-review-show-best") === "1",
  tab: "moves", coachSettings: null,
  auto: localStorage.getItem("chess-review-auto") === "1",          // analyse new games as they are fetched
  withCoach: localStorage.getItem("chess-review-coach") === "1",    // ask the coach after each analysis
  jobs: {}, jobsTimer: null, jobsBusy: false, jobsEpoch: 0,
  line: null,      // an alternative line being explored: { base: ply it branches from, moves: [...], busy }
  sel: null,       // square of the piece picked up for a move
  promo: null };   // a promotion waiting for its piece: { to, options }
const legalCache = new Map();     // FEN -> { moves, over }, or a promise of it while it loads
const exploreCache = new Map();   // alternative moves already evaluated
let drag = null;                  // the piece being dragged: { from, x, y, ghost, wasSelected }
let legalTimer = null;
const $ = (id) => document.getElementById(id);

function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "style") el.style.cssText = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c != null && c !== false) el.append(c);
  return el;
}
function svg(tag, attrs) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, v);
  return el;
}
function badge(cls) {
  const c = CLASSES[cls];
  return h("span", { class: "badge" + (LIGHT_INK.has(cls) ? "" : " dark-ink"), style: `--cls: var(--c-${cls})`, title: c.label }, c.glyph);
}

async function api(path, body) {
  const res = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : undefined);
  const data = await res.json().catch(() => ({ error: "Unexpected response from the local server." }));
  if (!res.ok) throw new Error(data.error || "Request failed.");
  return data;
}

/* ------------------------------------------------------------ formatting */
function evalText(e, signed) {
  if (!e) return "";
  if (e.mate != null) {
    if (e.mate === 0) return "#";
    return (signed ? (e.mate > 0 ? "+" : "−") : "") + "M" + Math.abs(e.mate);
  }
  const v = e.cp / 100;
  return (signed ? (v > 0 ? "+" : v < 0 ? "−" : "") : "") + Math.abs(v).toFixed(1);
}
function clockText(sec) {
  if (sec == null) return "";
  const s = Math.max(0, sec), m = Math.floor(s / 60), r = s - m * 60;
  if (m >= 60) return `${Math.floor(m / 60)}:${String(m % 60).padStart(2, "0")}:${String(Math.floor(r)).padStart(2, "0")}`;
  return s < 20 ? `${m}:${r.toFixed(1).padStart(4, "0")}` : `${m}:${String(Math.floor(r)).padStart(2, "0")}`;
}
function lineText(sans, startPly) {
  const out = [];
  sans.forEach((san, i) => {
    const ply = startPly + i, n = Math.floor(ply / 2) + 1;
    if (ply % 2 === 0) out.push(`${n}. ${san}`);
    else out.push(i === 0 ? `${n}… ${san}` : san);
  });
  return out.join(" ");
}
function moveLabel(mv) { return `${mv.number}${mv.color === "w" ? "." : "…"} ${mv.san}`; }
function dateText(ts) {
  return ts ? new Date(ts * 1000).toLocaleDateString(undefined, { day: "numeric", month: "short" }) : "";
}

/* ----------------------------------------------------------------- games */
async function fetchGames(username) {
  $("fetch-status").textContent = "Fetching games…";
  $("fetch-btn").disabled = true;
  try {
    const data = await api(`/api/games?username=${encodeURIComponent(username)}&limit=40`);
    state.username = data.username;
    state.games = data.games;
    localStorage.setItem("chess-review-username", data.username);
    $("fetch-status").textContent = data.stale ? "Chess.com unreachable: showing saved games." : `${data.games.length} games`;
    renderGames();
    pollJobs();
    autoAnalyse();
  } catch (err) {
    $("fetch-status").textContent = err.message;
  } finally {
    $("fetch-btn").disabled = false;
  }
}

function renderGames() {
  const list = $("games");
  list.replaceChildren();
  $("games-empty").hidden = state.games.length > 0;
  for (const g of state.games) {
    const opp = g.user_color === "w" ? g.black : g.white;
    const letter = { win: "W", loss: "L", draw: "D" }[g.outcome];
    list.append(h("li", { class: g.id === state.gameId ? "selected" : "", "data-id": g.id },
      h("button", { class: "game", onclick: () => loadGame(g.id) },
        h("span", { class: `outcome ${g.outcome}`, title: g.outcome }, letter),
        h("span", { class: "game-main" },
          h("div", { class: "game-opp" }, `${opp.username} `, h("span", { class: "muted" }, `(${opp.rating ?? "?"})`)),
          h("div", { class: "game-meta" }, g.new ? h("span", { class: "new-tag", title: "New since the last fetch" }, "new") : null,
            [g.time_class, dateText(g.end_time), g.user_color === "w" ? "White" : "Black"].filter(Boolean).join(" · ")))),
      h("span", { class: "game-side" })));
    renderGameSide(g);
  }
}

/* Right-hand end of a game's row: a spinner while it is analysed, its accuracy
   once it has been, a button to analyse it otherwise. */
function renderGameSide(g) {
  const side = document.querySelector(`#games li[data-id="${g.id}"] .game-side`);
  if (!side) return;
  const job = state.jobs[g.id];
  const acc = g.accuracy ? g.accuracy[g.user_color] : null;
  if (isActive(job)) {
    const text = job.status === "running" ? `${job.total ? Math.round((100 * job.done) / job.total) : 0}%` : "queued";
    side.replaceChildren(h("span", { class: "game-busy", role: "status", "aria-label": `Analysing, ${text}` },
      h("span", { class: "spinner", "aria-hidden": "true" }), text));
  } else if (acc != null) {
    side.replaceChildren(h("span", { class: "game-acc" },
      h("b", {}, isCoaching(job) ? h("span", { class: "spinner small", role: "status", "aria-label": "The coach is reviewing this game" }) : null, acc.toFixed(1)),
      "accuracy"));
  } else {
    const failed = job?.status === "error";
    side.replaceChildren(h("button", { class: "btn game-analyse", onclick: () => startAnalysis(g.id),
      title: (failed ? `Analysis failed: ${job.error}. ` : "") + analyseHint() }, failed ? "Retry" : "Analyse"));
  }
}
const renderGameSides = () => state.games.forEach(renderGameSide);
const analyseHint = () => `Analyse at ${$("depth").value} depth${state.withCoach ? ", then ask the coach" : ""}`;

async function loadGame(id, keepPly) {
  try {
    const data = await api(`/api/game?username=${encodeURIComponent(state.username)}&id=${id}`);
    state.gameId = id;
    state.game = data.game;
    state.data = data;
    if (!keepPly) {
      state.ply = 0;
      state.flipped = data.game.user_color === "b";
      state.line = null;
    }
    state.sel = state.promo = null;
    renderGames();
    renderReviewShell();
    render();
    evaluateLine();     // a line explored before the game was analysed gets its evaluations now
    pollJobs();
  } catch (err) {
    $("fetch-status").textContent = err.message;
  }
}

/* -------------------------------------------------------------- analysis */
// Analyses and coach reviews run on the server, for any number of games, whether
// or not the game is open here. One poller follows them all.
const isActive = (job) => !!job && (job.status === "queued" || job.status === "running");
const isCoaching = (job) => job?.coach?.status === "running";

async function startAnalysis(id, withCoach = state.withCoach) {
  try {
    jobStarted(id, await api("/api/analyse", { username: state.username, id, depth: $("depth").value, coach: withCoach }));
  } catch (err) {
    $(id === state.gameId ? "analyse-status" : "fetch-status").textContent = err.message;
  }
}

function jobStarted(id, job) {
  state.jobsEpoch++;                 // an answer to an older poll must not overwrite this
  state.jobs[id] = job;
  const g = state.games.find((x) => x.id === id);
  if (g) renderGameSide(g);
  if (id === state.gameId) renderJobStatus();
  pollJobs();
}

function autoAnalyse() {
  if (!state.auto) return;
  for (const g of state.games) {
    if (g.new && !g.accuracy && !state.jobs[g.id]) startAnalysis(g.id, false);   // Stockfish only: no unattended coach runs
  }
}

function pollJobs() {
  if (!state.jobsTimer && !state.jobsBusy) refreshJobs();
}

async function refreshJobs() {
  state.jobsTimer = null;
  state.jobsBusy = true;
  const epoch = state.jobsEpoch;
  let jobs = null;
  try {
    jobs = (await api("/api/jobs")).jobs;
  } catch (err) { /* server unreachable: try again below while something is running */ }
  state.jobsBusy = false;
  const current = epoch === state.jobsEpoch;
  if (jobs && current) await applyJobs(jobs);
  if (!current) state.jobsTimer = setTimeout(refreshJobs, 0);
  else if (Object.values(state.jobs).some((j) => isActive(j) || isCoaching(j))) state.jobsTimer = setTimeout(refreshJobs, jobs ? 500 : 2000);
}

async function applyJobs(jobs) {
  const before = state.jobs;
  state.jobs = jobs;
  let reload = false;
  for (const [id, job] of Object.entries(jobs)) {
    const was = before[id];
    const g = state.games.find((x) => x.id === id);
    if (g && job.status === "done" && job.accuracy) g.accuracy = job.accuracy;
    if (g && JSON.stringify(was) !== JSON.stringify(job)) renderGameSide(g);
    if (id !== state.gameId) continue;
    if (isActive(was) && job.status === "done") reload = true;
    if (isCoaching(was) && job.coach.status === "done") { reload = true; state.tab = "coach"; }
  }
  if (reload) await loadGame(state.gameId, true);
  else if (state.data) renderJobStatus();
}

/* Progress and errors of the open game's analysis and coach review. */
function renderJobStatus() {
  const { data } = state;
  const job = state.jobs[state.gameId];
  const analysing = isActive(job), coaching = isCoaching(job);
  let text = data.analysed ? `${data.engine.name}, ${Math.round(data.engine.nodes / 1000)}k nodes per move` : "";
  let error = false, coachText = "", coachError = false;
  if (analysing) {
    const running = job.status === "running" && job.total > 0;
    $("progress-fill").style.width = running ? `${(100 * job.done) / job.total}%` : "0";
    text = running ? `${job.done}/${job.total} positions` : job.status === "queued" ? "Waiting for another analysis…" : "Starting…";
  } else if (job?.status === "error") {
    text = `Analysis failed: ${job.error}`; error = true;
  } else if (coaching) {
    text = `Coach: asking Claude… ${job.coach.elapsed}s`;
    coachText = `Asking Claude… ${job.coach.elapsed}s`;
  } else if (job?.coach?.status === "error") {
    text = `Coach failed: ${job.coach.error}`; error = true;
    coachText = job.coach.error; coachError = true;
  }
  if (!data.analysed) coachText = "Analyse the game first: the coach works from the Stockfish analysis.";
  $("progress").hidden = !analysing;
  $("analyse-btn").disabled = analysing || coaching;
  $("analyse-status").textContent = text;
  $("analyse-status").classList.toggle("error", error);
  $("coach-btn").disabled = !data.analysed || analysing || coaching;
  setCoachStatus(coachText, coachError);
}

/* ----------------------------------------------------------------- coach */
const coachMoment = (ply) => state.data?.coach?.moments.find((m) => m.ply === ply) || null;
const modelLabel = (id) => state.coachSettings?.models.find((m) => m.id === id)?.label || id;
const tokensText = (n) => (n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n));

function setCoachStatus(text, isError) {
  $("coach-status").textContent = text;
  $("coach-status").classList.toggle("error", !!isError);
}

function setTab(tab) {
  state.tab = tab;
  for (const name of ["moves", "coach"]) {
    $(`tab-${name}`).classList.toggle("current", name === tab);
    $(`tab-${name}`).setAttribute("aria-selected", String(name === tab));
    $(name).hidden = name !== tab;
  }
  $("counts").hidden = tab === "coach";   // leave the room to the review text
  if (state.data) renderComment();        // the coach's note shows here only while its tab is closed
  if (tab === "moves") $("moves").querySelector(".move.current")?.scrollIntoView({ block: "nearest" });
}

async function loadCoachSettings() {
  try {
    state.coachSettings = await api("/api/coach/settings");
    renderCoachSettings();
  } catch (err) {
    setCoachStatus(err.message, true);
  }
}

function renderCoachSettings() {
  const s = state.coachSettings;
  if (!s) return;
  for (const radio of document.querySelectorAll('#coach-settings input[name="provider"]')) radio.checked = radio.value === s.provider;
  $("coach-model").replaceChildren(...s.models.map((m) =>
    h("option", { value: m.id, selected: m.id === s.model }, `${m.label}: ${m.note} ($${m.input} in / $${m.output} out per million tokens)`)));
  $("coach-effort").replaceChildren(...s.efforts.map((e) => h("option", { value: e, selected: e === s.effort }, EFFORT_LABEL[e] || e)));
  const config = `${modelLabel(s.model)} · ${s.effort} effort · ${s.provider === "api" ? "API key" : "Claude membership"}`;
  $("coach-config").textContent = config;
  $("coach-settings-btn").title = `Coach settings (${config})`;
  $("with-coach").title = `Once the analysis is done, also ask the coach to explain the key moments (${config})`;
  updateSettingsForm();
}

function updateSettingsForm() {
  const s = state.coachSettings;
  const provider = document.querySelector('#coach-settings input[name="provider"]:checked')?.value || s.provider;
  $("api-key-row").hidden = provider !== "api";
  $("api-key-clear").hidden = !s.has_api_key;
  let note;
  if (provider === "subscription") {
    note = s.claude_cli
      ? "Runs through Claude Code with the account it is signed in to. Reviews count toward your plan's usage limits; there is no separate charge."
      : "Claude Code was not found on this computer. Install it and sign in, or use an API key.";
  } else if (s.has_api_key) {
    note = "A key is saved on this computer. Each review is billed to that API account, and its cost is shown under the review.";
  } else if (s.env_api_key) {
    note = "Using the ANTHROPIC_API_KEY from the server's environment. Each review is billed to that API account.";
  } else {
    note = "No key saved yet. Paste one above: it is stored only in this app's data folder on this computer.";
  }
  $("coach-settings-note").textContent = note;
}

async function saveCoachSettings(extra) {
  const body = extra || {
    provider: document.querySelector('#coach-settings input[name="provider"]:checked')?.value,
    model: $("coach-model").value,
    effort: $("coach-effort").value,
  };
  if (!extra && $("api-key").value.trim()) body.api_key = $("api-key").value.trim();
  try {
    state.coachSettings = await api("/api/coach/settings", body);
    $("api-key").value = "";
    renderCoachSettings();
    return true;
  } catch (err) {
    $("coach-settings-note").textContent = err.message;
    return false;
  }
}

async function runCoach() {
  if (!state.data?.analysed) return;
  const id = state.gameId;
  try {
    jobStarted(id, await api("/api/coach", { username: state.username, id }));
  } catch (err) {
    setCoachStatus(err.message, true);
  }
}

function renderCoach() {
  const { data } = state;
  const out = $("coach-output");
  out.replaceChildren();
  const c = data.coach;
  $("coach-btn").textContent = c ? "Regenerate" : "Explain key moments";
  $("coach-btn").classList.toggle("primary", !c);
  if (!c) return;
  out.append(h("p", { class: "coach-summary" }, c.summary));
  if (c.moments.length) {
    out.append(h("h3", {}, "Key moments"));
    for (const m of c.moments) {
      const mv = data.moves[m.ply - 1];
      out.append(h("button", { class: "moment", "data-ply": m.ply, onclick: () => goTo(m.ply) },
        h("span", { class: "moment-head" }, badge(mv.cls), moveLabel(mv), h("span", { class: "moment-kind" }, KIND_LABEL[m.kind] || "")),
        h("span", { class: "moment-title" }, m.title),
        h("span", { class: "moment-text" }, m.comment)));
    }
  }
  if (c.lessons.length) out.append(h("h3", {}, "Lessons"), h("ul", { class: "lessons" }, c.lessons.map((l) => h("li", {}, l))));
  const u = c.usage, cost = `$${u.cost_usd < 0.01 ? u.cost_usd.toFixed(4) : u.cost_usd.toFixed(2)}`;
  out.append(h("p", { class: "coach-foot" },
    `${modelLabel(c.model)} · ${c.effort} effort · ${tokensText(u.input_tokens)} tokens in, ${tokensText(u.output_tokens)} out · ` +
    (u.billed ? `cost about ${cost}` : `on your Claude membership (about ${cost} at API prices)`)));
}

/* ---------------------------------------------------------------- render */
function renderReviewShell() {
  const { game, data } = state;
  $("review-empty").hidden = true;
  $("review").hidden = false;
  $("game-title").textContent = `${game.white.username} vs ${game.black.username}`;
  const resultText = { win: "You won", loss: "You lost", draw: "Draw" }[game.outcome];
  $("game-sub").textContent = [resultText, game.opening, game.time_class].filter(Boolean).join(" · ");
  $("analyse-btn").textContent = data.analysed ? "Re-analyse" : "Analyse game";
  $("analyse-btn").classList.toggle("primary", !data.analysed);
  $("analysis").hidden = !data.analysed;
  if (data.analysed) {
    $("acc-w-name").textContent = `${game.white.username} (White)`;
    $("acc-b-name").textContent = `${game.black.username} (Black)`;
    $("acc-w").textContent = data.summary.w.accuracy?.toFixed(1) ?? "–";
    $("acc-b").textContent = data.summary.b.accuracy?.toFixed(1) ?? "–";
    for (const c of ["w", "b"]) {
      const e = data.elo?.[c];
      $(`elo-${c}`).hidden = !e;
      if (!e) continue;
      $(`elo-${c}-value`).textContent = e.elo;
      $(`elo-${c}-range`).textContent = `${e.low}–${e.high}`;
      $(`elo-${c}`).title = `Estimated from how this game was played, without looking at either player's rating. ` +
        `About half of the players who play a game like this are rated between ${e.low} and ${e.high}.`;
    }
    renderCounts();
  }
  renderMoves();
  renderCoach();
  renderJobStatus();
  setTab(state.tab);
}

function renderCounts() {
  const { w, b } = state.data.summary;
  const table = $("counts");
  table.replaceChildren(h("tr", {}, h("th", {}), h("th", {}, "White"), h("th", {}, "Black")));
  for (const cls of CLASS_ORDER) {
    if (cls === "forced" && !w.counts.forced && !b.counts.forced) continue;
    const cell = (n) => h("td", { class: n ? "" : "zero" }, String(n));
    table.append(h("tr", {}, h("td", {}, h("span", { class: "cls-name" }, badge(cls), CLASSES[cls].label)), cell(w.counts[cls]), cell(b.counts[cls])));
  }
}

function renderMoves() {
  const box = $("moves");
  box.replaceChildren();
  const moves = state.data.moves;
  if (moves.length && moves[0].color === "b") box.append(h("span", { class: "move-no" }, `${moves[0].number}.`), h("span", {}));
  moves.forEach((mv, i) => {
    if (mv.color === "w") box.append(h("span", { class: "move-no" }, `${mv.number}.`));
    box.append(h("button", { class: "move" + (coachMoment(i + 1) ? " key" : ""), "data-ply": i + 1, onclick: () => goTo(i + 1),
      title: coachMoment(i + 1) ? "Key moment" : null },
      mv.cls ? badge(mv.cls) : null,
      h("span", {}, mv.san),
      mv.spent != null ? h("span", { class: "spent" }, `${mv.spent.toFixed(mv.spent < 10 ? 1 : 0)}s`) : null));
  });
}

function parseFen(fen) {
  const rows = fen.split(" ")[0].split("/");
  const grid = [];
  rows.forEach((row, i) => {
    const rank = 7 - i;
    let file = 0;
    for (const ch of row) {
      if (/\d/.test(ch)) file += Number(ch);
      else { grid[rank * 8 + file] = ch; file += 1; }
    }
  });
  return grid;
}
const sqIndex = (name) => (name.charCodeAt(0) - 97) + 8 * (Number(name[1]) - 1);

/* What the board shows: a position of the game, or the end of the alternative
   line. `pos` is that position (with its evaluation once known), `mv` the move
   that led to it, `before` the position it was played from. */
function view() {
  const { data, ply, line } = state;
  if (line) {
    const k = line.moves.length - 1, mv = line.moves[k];
    return { fen: mv.fen, pos: mv.pos, mv, before: k > 0 ? line.moves[k - 1].pos : data.positions[line.base], ply: line.base + k + 1, inLine: true };
  }
  return { fen: data.positions[ply].fen, pos: data.positions[ply], mv: ply > 0 ? data.moves[ply - 1] : null,
    before: ply > 0 ? data.positions[ply - 1] : null, ply, inLine: false };
}

function renderBoard() {
  const { data, flipped, showBest } = state;
  const v = view(), mv = v.mv;
  const grid = parseFen(v.fen);
  const turn = v.fen.split(" ")[1];
  const from = mv ? sqIndex(mv.uci.slice(0, 2)) : -1;
  const to = mv ? sqIndex(mv.uci.slice(2, 4)) : -1;
  const legal = legalNow(v.fen);
  const targets = new Set(state.sel && legal ? legal.moves.filter((m) => m.uci.startsWith(state.sel)).map((m) => m.uci.slice(2, 4)) : []);
  const board = $("board");
  board.replaceChildren();
  for (let row = 0; row < 8; row++) {
    for (let col = 0; col < 8; col++) {
      const rank = flipped ? row : 7 - row, file = flipped ? 7 - col : col;
      const idx = rank * 8 + file, name = "abcdefgh"[file] + (rank + 1);
      const sq = h("div", { class: `sq ${(rank + file) % 2 ? "light" : "dark"}` });
      if (idx === from || idx === to) {
        sq.classList.add("hl");
        if (mv.cls) sq.style.setProperty("--hl", `var(--c-${mv.cls})`);
      }
      if (col === 0) sq.append(h("span", { class: "coord rank" }, String(rank + 1)));
      if (row === 7) sq.append(h("span", { class: "coord file" }, "abcdefgh"[file]));
      const p = grid[idx];
      if (p) sq.append(h("span", { class: `piece ${p === p.toUpperCase() ? "w" : "b"}` }, GLYPHS[p.toLowerCase()] + "\uFE0E"));
      if (p && (p === p.toUpperCase()) === (turn === "w")) sq.classList.add("movable");
      if (name === state.sel) sq.classList.add("sel");
      if (targets.has(name)) sq.classList.add("target", p ? "occupied" : "empty");
      if (drag?.ghost && drag.from === name) sq.classList.add("dragging");
      if (idx === to && mv.cls) sq.append(badge(mv.cls));
      board.append(sq);
    }
  }
  $("board-box").classList.toggle("exploring", v.inLine);
  $("explore-chip").hidden = !v.inLine;
  renderPromotion();
  const arrows = $("arrows");
  arrows.replaceChildren();
  if (!showBest || !data.analysed) return;
  // What should have been played instead of the last move, then what is best now.
  if (mv && v.before.best_uci && v.before.best_uci !== mv.uci) drawArrow(arrows, v.before.best_uci, "--c-best", 0.17);
  if (v.pos.best_uci) drawArrow(arrows, v.pos.best_uci, "--accent", 0.12);
}

function renderPromotion() {
  const box = $("promo"), promo = state.promo;
  box.hidden = !promo;
  if (!promo) return;
  const f = promo.to.charCodeAt(0) - 97, r = Number(promo.to[1]) - 1;
  const col = state.flipped ? 7 - f : f, top = (state.flipped ? r : 7 - r) === 0;
  box.style.left = `${col * 12.5}%`;
  box.style.top = top ? "0" : "50%";
  box.classList.toggle("up", !top);     // queen next to the promotion square
  const names = { q: "Queen", r: "Rook", b: "Bishop", n: "Knight" };
  box.replaceChildren(...Object.keys(names).map((p) => h("button", { type: "button", title: names[p], "aria-label": `Promote to ${names[p].toLowerCase()}`,
    onclick: () => playMove(promo.options.find((o) => o.uci[4] === p)) },
    h("span", { class: `piece ${promo.to[1] === "8" ? "w" : "b"}` }, GLYPHS[p] + "\uFE0E"))));
}

/* ------------------------------------------------- trying other moves --- */
// The server knows the rules: for a position it lists every legal move with the
// position it leads to, and the page keeps the line of moves tried.
const legalNow = (fen) => { const hit = legalCache.get(fen); return hit && !(hit instanceof Promise) ? hit : null; };

function ensureLegal(fen) {
  const hit = legalCache.get(fen);
  if (hit) return Promise.resolve(hit);
  if (legalCache.size > 600) legalCache.clear();
  const loading = api(`/api/legal?fen=${encodeURIComponent(fen)}`).then(
    (res) => { legalCache.set(fen, res); return res; },
    () => { legalCache.delete(fen); return null; });
  legalCache.set(fen, loading);
  return loading;
}

function squareAt(x, y) {
  const r = $("board").getBoundingClientRect();
  const col = Math.floor(((x - r.left) / r.width) * 8), row = Math.floor(((y - r.top) / r.height) * 8);
  if (col < 0 || col > 7 || row < 0 || row > 7) return null;
  return "abcdefgh"[state.flipped ? 7 - col : col] + ((state.flipped ? row : 7 - row) + 1);
}

function select(sq) {
  state.sel = sq;
  state.promo = null;
  renderBoard();
  const fen = view().fen;
  if (sq && !legalNow(fen)) ensureLegal(fen).then(() => { if (state.sel === sq && state.data && view().fen === fen) renderBoard(); });
}

function boardDown(e) {
  if (e.button !== 0 || !state.data) return;
  const sq = squareAt(e.clientX, e.clientY);
  if (!sq) return;
  e.preventDefault();
  const fen = view().fen;
  const piece = parseFen(fen)[sqIndex(sq)];
  const own = piece && (piece === piece.toUpperCase()) === (fen.split(" ")[1] === "w");
  if (state.sel && state.sel !== sq && !own) return tryMove(state.sel, sq);      // second click: the target
  if (!own) return select(null);
  drag = { from: sq, x: e.clientX, y: e.clientY, ghost: null, wasSelected: state.sel === sq, piece };
  $("board").setPointerCapture(e.pointerId);
  select(sq);
}

function boardMove(e) {
  if (!drag) return;
  const box = $("board-box").getBoundingClientRect();
  if (!drag.ghost) {
    if (Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 5) return;           // still a click
    drag.ghost = h("span", { class: `piece ${drag.piece === drag.piece.toUpperCase() ? "w" : "b"} drag-ghost` }, GLYPHS[drag.piece.toLowerCase()] + "\uFE0E");
    $("board-box").append(drag.ghost);
    renderBoard();
  }
  drag.ghost.style.left = `${e.clientX - box.left}px`;
  drag.ghost.style.top = `${e.clientY - box.top}px`;
}

function boardUp(e) {
  if (!drag) return;
  const d = drag;
  drag = null;
  d.ghost?.remove();
  if (e.type === "pointercancel") return select(null);
  const target = squareAt(e.clientX, e.clientY);
  if (d.ghost) return target && target !== d.from ? tryMove(d.from, target) : select(null);   // dropped
  if (d.wasSelected) select(null);                                                            // a second click on the piece puts it down
}

async function tryMove(from, to) {
  const fen = view().fen;
  const legal = await ensureLegal(fen);
  if (!state.data || view().fen !== fen) return;
  const options = (legal?.moves || []).filter((m) => m.uci.slice(0, 4) === from + to);
  if (!options.length) return select(null);
  if (options.length === 1) return playMove(options[0]);
  state.sel = null;
  state.promo = { to, options };          // a pawn reaching the last rank: ask for the piece
  renderBoard();
}

function playMove(m) {
  const { data } = state;
  state.sel = state.promo = null;
  // The move of the game itself is not an alternative: just step forward.
  if (!state.line && state.ply < data.moves.length && data.moves[state.ply].uci === m.uci) return goTo(state.ply + 1);
  const [, turn, , , , fullmove] = view().fen.split(" ");
  if (!state.line) state.line = { base: state.ply, moves: [], busy: false };
  state.line.moves.push({ uci: m.uci, san: m.san, fen: m.fen, number: Number(fullmove), color: turn,
    pos: { fen: m.fen }, cls: null, loss: 0, pending: data.analysed, failed: null });
  render();
  evaluateLine();
}

/* Evaluate the line's moves in order: a move is judged against the evaluation
   of the position before it, which for a later move is the previous answer. */
async function evaluateLine() {
  const line = state.line, { data } = state;
  if (!line || !data.analysed || line.busy) return;
  const k = line.moves.findIndex((m) => !m.pos.eval);
  if (k < 0 || line.moves[k].failed) return;
  const mv = line.moves[k];
  const before = k > 0 ? line.moves[k - 1].pos : data.positions[line.base];
  const prevLoss = k > 0 ? line.moves[k - 1].loss : line.base > 0 ? data.moves[line.base - 1].loss : 0;
  const body = { fen: before.fen, uci: mv.uci, nodes: data.engine.nodes, before: { cp: before.eval.cp, best_uci: before.best_uci }, prev_loss: prevLoss };
  const key = JSON.stringify(body);
  line.busy = true;
  mv.pending = true;
  try {
    const res = exploreCache.get(key) || await api("/api/explore", body);
    exploreCache.set(key, res);
    Object.assign(mv.pos, { eval: res.eval, wp_white: res.wp_white, pv: res.pv, best_uci: res.best_uci });
    mv.cls = res.cls;
    mv.loss = res.loss;
  } catch (err) {
    mv.failed = err.message;
  }
  mv.pending = false;
  line.busy = false;
  if (state.line !== line) return;        // the line was left meanwhile
  render();
  evaluateLine();
}

function popLine() {
  const line = state.line;
  line.moves.pop();
  if (!line.moves.length) state.line = null;
  state.sel = state.promo = null;
  render();
}
const stepBack = () => (state.line ? popLine() : goTo(state.ply - 1));
const stepForward = () => { if (!state.line) goTo(state.ply + 1); };   // a line has no "next": it ends where the user stopped

function renderLine() {
  const line = state.line;
  $("line-strip").hidden = !line;
  $("nav-next").disabled = !!line;
  if (!line) return;
  const start = line.base > 0 ? `after ${moveLabel(state.data.moves[line.base - 1])}` : "from the start";
  $("line-moves").replaceChildren(h("span", { class: "muted" }, `${start}:`), ...line.moves.map((m, i) =>
    h("span", { class: "line-move" },
      m.cls ? badge(m.cls) : m.pending ? h("span", { class: "spinner small", "aria-hidden": "true" }) : null,
      m.color === "w" || i === 0 ? moveLabel(m) : m.san)));
}

function drawArrow(root, uci, colorVar, width) {
  const pt = (name) => {
    const f = name.charCodeAt(0) - 97, r = Number(name[1]) - 1;
    return [(state.flipped ? 7 - f : f) + 0.5, (state.flipped ? r : 7 - r) + 0.5];
  };
  const [x1, y1] = pt(uci.slice(0, 2)), [x2, y2] = pt(uci.slice(2, 4));
  const len = Math.hypot(x2 - x1, y2 - y1), ux = (x2 - x1) / len, uy = (y2 - y1) / len;
  const head = width * 1.3, hx = x2 - ux * (head * 1.7), hy = y2 - uy * (head * 1.7);
  const color = getComputedStyle(document.documentElement).getPropertyValue(colorVar).trim();
  root.append(svg("line", { x1: x1 + ux * 0.25, y1: y1 + uy * 0.25, x2: hx, y2: hy, stroke: color, "stroke-width": width, "stroke-linecap": "round", opacity: 0.9 }));
  root.append(svg("polygon", { points: `${x2 - ux * 0.05},${y2 - uy * 0.05} ${hx - uy * head},${hy + ux * head} ${hx + uy * head},${hy - ux * head}`, fill: color, opacity: 0.9 }));
}

function clockAt(color, ply) {
  const moves = state.data.moves;
  for (let i = ply - 1; i >= 0; i--) if (moves[i].color === color && moves[i].clock != null) return moves[i].clock;
  const m = /^(\d+)(\+\d+)?$/.exec(state.game.time_control || "");
  return m && moves.some((x) => x.clock != null) ? Number(m[1]) : null;
}

function renderPlayers() {
  const bottom = state.flipped ? "b" : "w", top = bottom === "w" ? "b" : "w";
  const shownPly = state.ply;
  for (const [el, color] of [[$("player-top"), top], [$("player-bottom"), bottom]]) {
    const p = color === "w" ? state.game.white : state.game.black;
    const clock = clockAt(color, shownPly);
    el.replaceChildren(
      h("span", { class: "player-name" }, `${p.username} `, h("span", { class: "muted" }, `(${p.rating ?? "?"})`)),
      clock != null ? h("span", { class: "clock" }, clockText(clock)) : null);
  }
}

function renderEvalBar() {
  const bar = $("evalbar");
  const pos = view().pos;
  bar.style.visibility = state.data.analysed ? "visible" : "hidden";
  if (!state.data.analysed) return;
  bar.classList.toggle("pending", !pos.eval);     // an alternative move still being evaluated: keep the last value, dimmed
  if (!pos.eval) return;
  const whiteAhead = pos.wp_white >= 50;
  bar.classList.toggle("flipped", state.flipped);
  $("evalbar-white").style.height = `${pos.wp_white}%`;
  const label = $("evalbar-label");
  label.textContent = evalText(pos.eval, false);
  label.classList.toggle("top", whiteAhead === state.flipped);
  label.classList.toggle("on-dark", !whiteAhead);
  bar.title = `Evaluation: ${evalText(pos.eval, true)} (White's view)`;
}

function renderComment() {
  const box = $("comment");
  const { data } = state;
  const v = view(), mv = v.mv, ply = v.ply;
  if (!data.analysed || !mv) { box.hidden = true; return; }
  box.hidden = false;
  if (!mv.cls) {                                   // an alternative move the engine has not answered for yet
    box.style.removeProperty("--cls");
    box.replaceChildren(h("div", { class: "comment-head" }, mv.failed ? `${moveLabel(mv)} could not be evaluated: ${mv.failed}`
      : [h("span", { class: "spinner small", "aria-hidden": "true" }), `${moveLabel(mv)}: evaluating…`]));
    return;
  }
  box.style.setProperty("--cls", `var(--c-${mv.cls})`);
  const c = CLASSES[mv.cls];
  const before = v.before, after = v.pos;
  const parts = [h("div", { class: "comment-head" }, badge(mv.cls), `${moveLabel(mv)} ${c.text}`,
    h("span", { class: "eval", title: "Evaluation before → after (White's view)" }, `${evalText(before.eval, true)} → ${evalText(after.eval, true)}`))];
  if (before.pv.length && mv.cls !== "best" && mv.cls !== "brilliant" && mv.cls !== "forced") {
    parts.push(h("p", { class: "line" }, "Best was ", h("b", {}, lineText(before.pv.slice(0, 1), ply - 1)), before.pv.length > 1 ? ` ${lineText(before.pv.slice(1, 5), ply)}` : ""));
    if (mv.loss >= 5 && after.pv.length) parts.push(h("p", { class: "line" }, "Now possible: ", h("b", {}, lineText(after.pv.slice(0, 1), ply)), after.pv.length > 1 ? ` ${lineText(after.pv.slice(1, 5), ply + 1)}` : ""));
  } else if (after.pv.length) {
    parts.push(h("p", { class: "line" }, "Expected: ", lineText(after.pv.slice(0, 5), ply)));
  }
  const moment = v.inLine ? null : coachMoment(ply);
  if (moment && state.tab !== "coach") parts.push(h("p", { class: "coach-note" }, h("b", {}, `Coach: ${moment.title}. `), moment.comment));
  box.replaceChildren(...parts);
}

function renderGraph() {
  const el = $("graph");
  el.replaceChildren();
  if (!state.data.analysed) return;
  const W = el.clientWidth || 360, H = el.clientHeight || 92;
  el.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const pos = state.data.positions, n = pos.length - 1;
  const x = (i) => (n ? (i / n) * W : 0), y = (wp) => H - (wp / 100) * H;
  el.append(svg("rect", { x: 0, y: 0, width: W, height: H, fill: "var(--graph-black)" }));
  let d = `M0,${H}`;
  pos.forEach((p, i) => { d += ` L${x(i).toFixed(1)},${y(p.wp_white).toFixed(1)}`; });
  el.append(svg("path", { d: `${d} L${W},${H} Z`, fill: "var(--graph-white)" }));
  el.append(svg("line", { x1: 0, x2: W, y1: H / 2, y2: H / 2, stroke: "var(--grid)", "stroke-width": 1, "stroke-dasharray": "3 3" }));
  el.append(svg("line", { id: "graph-cursor", x1: 0, x2: 0, y1: 0, y2: H, stroke: "var(--accent)", "stroke-width": 2 }));
  state.data.moves.forEach((mv, i) => {
    if (!GRAPH_MARKS.has(mv.cls)) return;
    el.append(svg("circle", { cx: Math.min(W - 5, Math.max(5, x(i + 1))).toFixed(1), cy: Math.min(H - 5, Math.max(5, y(pos[i + 1].wp_white))).toFixed(1), r: 4, fill: `var(--c-${mv.cls})`, stroke: "var(--surface)", "stroke-width": 1.5 }));
  });
  updateGraphCursor();
}
function updateGraphCursor() {
  const cur = document.getElementById("graph-cursor");
  if (!cur) return;
  const el = $("graph"), W = el.clientWidth || 360, n = state.data.positions.length - 1;
  const cx = n ? (state.ply / n) * W : 0;
  cur.setAttribute("x1", cx); cur.setAttribute("x2", cx);
}
function graphPly(evt) {
  const rect = $("graph").getBoundingClientRect(), n = state.data.positions.length - 1;
  return Math.max(0, Math.min(n, Math.round(((evt.clientX - rect.left) / rect.width) * n)));
}
function graphHover(evt) {
  const tip = $("graph-tip");
  if (!state.data?.analysed) return;
  const ply = graphPly(evt);
  const mv = ply > 0 ? state.data.moves[ply - 1] : null;
  tip.hidden = false;
  tip.replaceChildren(...(mv ? [badge(mv.cls), `${moveLabel(mv)} · ${evalText(state.data.positions[ply].eval, true)}`] : ["Start"]));
  const box = $("graph-box").getBoundingClientRect();
  const left = Math.max(0, Math.min(box.width - tip.offsetWidth, evt.clientX - box.left - tip.offsetWidth / 2));
  tip.style.left = `${left}px`;
}

function render() {
  renderBoard();
  renderPlayers();
  renderEvalBar();
  renderLine();
  renderComment();
  renderGraph();
  clearTimeout(legalTimer);       // have the legal moves ready before a piece is picked up
  legalTimer = setTimeout(() => { if (state.data) ensureLegal(view().fen); }, 80);
  const bestOn = state.showBest && state.data.analysed;
  $("show-best").disabled = !state.data.analysed;
  $("show-best").setAttribute("aria-pressed", String(bestOn));
  $("best-legend").hidden = !bestOn;
  for (const el of $("moves").querySelectorAll(".move.current")) el.classList.remove("current");
  const cur = $("moves").querySelector(`.move[data-ply="${state.ply}"]`);
  if (cur) { cur.classList.add("current"); if (state.tab === "moves") cur.scrollIntoView({ block: "nearest" }); }
  for (const el of $("coach-output").querySelectorAll(".moment")) {
    const on = Number(el.dataset.ply) === state.ply;
    el.classList.toggle("current", on);
    if (on && state.tab === "coach") el.scrollIntoView({ block: "nearest" });
  }
}

function goTo(ply) {
  if (!state.data) return;
  state.line = state.sel = state.promo = null;     // any real move leaves the alternative line
  state.ply = Math.max(0, Math.min(state.data.moves.length, ply));
  render();
}

/* ---------------------------------------------------------------- events */
$("fetch-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const name = $("username").value.trim();
  if (name) fetchGames(name);
});
$("analyse-btn").addEventListener("click", () => { if (state.gameId) startAnalysis(state.gameId); });
$("auto-analyse").addEventListener("click", () => {
  state.auto = !state.auto;
  localStorage.setItem("chess-review-auto", state.auto ? "1" : "0");
  renderSwitches();
  autoAnalyse();
});
$("with-coach").addEventListener("click", () => {
  state.withCoach = !state.withCoach;
  localStorage.setItem("chess-review-coach", state.withCoach ? "1" : "0");
  renderSwitches();
  renderGameSides();
});
$("depth").addEventListener("change", () => {
  localStorage.setItem("chess-review-depth", $("depth").value);
  renderGameSides();
});
$("nav-first").addEventListener("click", () => goTo(0));
$("nav-prev").addEventListener("click", () => { if (state.data) stepBack(); });
$("nav-next").addEventListener("click", () => { if (state.data) stepForward(); });
$("line-exit").addEventListener("click", () => goTo(state.ply));
$("board").addEventListener("pointerdown", boardDown);
$("board").addEventListener("pointermove", boardMove);
$("board").addEventListener("pointerup", boardUp);
$("board").addEventListener("pointercancel", boardUp);
$("nav-last").addEventListener("click", () => goTo(Infinity));
$("flip").addEventListener("click", () => { if (state.data) { state.flipped = !state.flipped; render(); } });
$("show-best").addEventListener("click", () => {
  state.showBest = !state.showBest;
  localStorage.setItem("chess-review-show-best", state.showBest ? "1" : "0");
  render();
});
$("graph").addEventListener("click", (e) => { if (state.data?.analysed) goTo(graphPly(e)); });
$("graph").addEventListener("mousemove", graphHover);
$("graph").addEventListener("mouseleave", () => { $("graph-tip").hidden = true; });
window.addEventListener("resize", () => { if (state.data) renderGraph(); });
$("tab-moves").addEventListener("click", () => setTab("moves"));
$("tab-coach").addEventListener("click", () => setTab("coach"));
$("coach-btn").addEventListener("click", runCoach);
$("coach-settings-btn").addEventListener("click", () => {
  const form = $("coach-settings");
  form.hidden = !form.hidden;
  $("coach-settings-btn").setAttribute("aria-expanded", String(!form.hidden));
});
$("coach-settings").addEventListener("change", (e) => { if (e.target.name === "provider") updateSettingsForm(); });
$("coach-settings").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (await saveCoachSettings()) { $("coach-settings").hidden = true; $("coach-settings-btn").setAttribute("aria-expanded", "false"); }
});
$("api-key-clear").addEventListener("click", () => saveCoachSettings({ api_key: "" }));
document.addEventListener("keydown", (e) => {
  if (!state.data || e.metaKey || e.ctrlKey || e.altKey) return;
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
  const keys = { ArrowLeft: stepBack, ArrowRight: stepForward, Home: () => goTo(0), End: () => goTo(Infinity),
    Escape: () => { if (state.sel || state.promo) select(null); else if (state.line) goTo(state.ply); },
    f: () => $("flip").click(), b: () => { if (!$("show-best").disabled) $("show-best").click(); } };
  const fn = keys[e.key];
  if (fn) { e.preventDefault(); fn(); }
});

function renderSwitches() {
  $("auto-analyse").setAttribute("aria-checked", String(state.auto));
  $("with-coach").setAttribute("aria-checked", String(state.withCoach));
}

if ([...$("depth").options].some((o) => o.value === localStorage.getItem("chess-review-depth"))) $("depth").value = localStorage.getItem("chess-review-depth");
renderSwitches();
loadCoachSettings();
pollJobs();
const saved = localStorage.getItem("chess-review-username");
if (saved) { $("username").value = saved; fetchGames(saved); }
