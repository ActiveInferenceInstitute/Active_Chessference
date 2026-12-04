/* Active_Chessference dashboard: vanilla JS single-page UI over the loopback JSON API. */
"use strict";

const SVG_NS = "http://www.w3.org/2000/svg";
const FILES = "abcdefgh";
// Filled glyphs for every piece; colour comes from CSS. U+FE0E asks for text presentation.
const GLYPHS = ["", "♟", "♞", "♝", "♜", "♛", "♚", "♟", "♞", "♝", "♜", "♛", "♚"].map(
  (g) => (g ? g + "︎" : g),
);
const PIECE_NAMES = ["empty", "white pawn", "white knight", "white bishop", "white rook",
  "white queen", "white king", "black pawn", "black knight", "black bishop", "black rook",
  "black queen", "black king"];

function el(tag, attrs = {}, children = []) {
  const svgTags = new Set(["svg", "g", "rect", "text", "line", "polyline", "circle", "defs", "marker", "path", "title"]);
  const node = svgTags.has(tag) ? document.createElementNS(SVG_NS, tag) : document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "text") node.textContent = value;
    else if (key === "onclick") node.addEventListener("click", value);
    else if (key === "onkeydown") node.addEventListener("keydown", value);
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of [].concat(children)) if (child) node.append(child);
  return node;
}

let toastTimer = null;
function toast(message) {
  const box = document.getElementById("toast");
  box.textContent = message;
  box.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => box.classList.remove("show"), 4500);
}

async function api(method, path, body) {
  const options = { method, headers: {} };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  const kind = response.headers.get("Content-Type") || "";
  const payload = kind.includes("json") ? await response.json() : await response.text();
  if (!response.ok) throw new Error(payload && payload.error ? payload.error : String(response.status));
  return payload;
}

function fmt(x, digits = 3) {
  return Number(x).toFixed(digits);
}

// ------------------------------------------------------------------ board

function squareName(index) {
  return FILES[index % 8] + String(Math.floor(index / 8) + 1);
}

function squareIndex(name) {
  return FILES.indexOf(name[0]) + 8 * (Number(name[1]) - 1);
}

function renderBoard(container, board, options = {}) {
  const { flipped = false, selected = null, targets = new Set(), lastMove = null,
    arrows = [], onSquare = null, size = 8, label = "Board" } = options;
  const unit = 10;
  const svg = el("svg", { viewBox: `0 0 ${size * unit} ${size * unit}`, role: "group", "aria-label": label });
  const defs = el("defs");
  arrows.forEach((arrow, i) => {
    defs.append(el("marker", { id: `head-${container.id}-${i}`, markerWidth: 4, markerHeight: 4,
      refX: 2, refY: 2, orient: "auto", markerUnits: "strokeWidth" },
    [el("path", { d: "M0,0 L4,2 L0,4 z", fill: arrow.color })]));
  });
  svg.append(defs);
  const position = (index) => {
    const file = index % size;
    const rank = Math.floor(index / size);
    const x = flipped ? size - 1 - file : file;
    const y = flipped ? rank : size - 1 - rank;
    return [x * unit, y * unit];
  };
  for (let index = 0; index < size * size; index += 1) {
    const [x, y] = position(index);
    const file = index % size;
    const rank = Math.floor(index / size);
    const name = FILES[file] + String(rank + 1);
    const code = board[index];
    const classes = ["sq", (file + rank) % 2 ? "sq-light" : "sq-dark"];
    const group = el("g", {
      class: "sq-group",
      tabindex: onSquare ? 0 : null,
      role: onSquare ? "button" : null,
      "aria-label": `${name} ${PIECE_NAMES[code] || ""}`.trim(),
      "data-square": name,
    });
    group.append(el("rect", { x, y, width: unit, height: unit, class: classes.join(" ") }));
    if (lastMove && (lastMove.includes(name))) {
      group.append(el("rect", { x, y, width: unit, height: unit, class: "sq-last" }));
    }
    if (selected === name) group.append(el("rect", { x, y, width: unit, height: unit, class: "sq-selected" }));
    if (targets.has(name)) {
      group.append(el("circle", { cx: x + unit / 2, cy: y + unit / 2, r: code ? 4.4 : 1.6,
        class: code ? "sq-capture" : "sq-target" }));
    }
    const showFile = flipped ? rank === size - 1 : rank === 0;
    const showRank = flipped ? file === size - 1 : file === 0;
    if (showFile) group.append(el("text", { x: x + unit - 2.4, y: y + unit - 0.8, class: "coord", text: FILES[file] }));
    if (showRank) group.append(el("text", { x: x + 0.6, y: y + 3, class: "coord", text: String(rank + 1) }));
    if (code) {
      const white = code <= 6;
      group.append(el("text", { x: x + unit / 2, y: y + unit / 2 + 0.4,
        class: `piece ${white ? "piece-white" : "piece-black"}`, text: GLYPHS[code] }));
    }
    if (onSquare) {
      group.classList.add("sq");
      group.addEventListener("click", () => onSquare(name));
      group.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") { event.preventDefault(); onSquare(name); }
      });
    }
    svg.append(group);
  }
  arrows.forEach((arrow, i) => {
    const [x1, y1] = position(squareIndex(arrow.from));
    const [x2, y2] = position(squareIndex(arrow.to));
    svg.append(el("line", { x1: x1 + unit / 2, y1: y1 + unit / 2, x2: x2 + unit / 2, y2: y2 + unit / 2,
      stroke: arrow.color, "stroke-width": arrow.width, class: "arrow",
      "marker-end": `url(#head-${container.id}-${i})` }));
  });
  container.replaceChildren(svg);
}

const ARROW_COLORS = ["#2f6fdb", "#8e5bd1", "#e07b39"];
function arrowsFor(ranked) {
  return (ranked || []).slice(0, 3).map((row, i) => ({
    from: row.from, to: row.to, color: ARROW_COLORS[i], width: Math.max(0.8, 2.2 - 0.5 * i),
  }));
}

// ------------------------------------------------------------- decomposition

function outcomeBar(outcome) {
  const bar = el("span", { class: "outcome-bar", role: "img",
    "aria-label": `loss ${fmt(outcome.loss, 2)}, draw ${fmt(outcome.draw, 2)}, win ${fmt(outcome.win, 2)}` });
  for (const key of ["loss", "draw", "win"]) {
    const seg = el("span", { class: `seg-${key}` });
    seg.style.width = `${(100 * outcome[key]).toFixed(1)}%`;
    bar.append(seg);
  }
  return bar;
}

function decompositionTable(ranked, chosen) {
  const head = ["Move", "G", "Cost", "Epistemic", "Future", "Risk", "Eval", "Outcome", "Q"];
  const table = el("table", {}, [el("thead", {}, [el("tr", {}, head.map((h) => el("th", { scope: "col", text: h })))])]);
  const body = el("tbody");
  for (const row of ranked) {
    const tr = el("tr", { class: row.uci === chosen ? "chosen" : null });
    tr.append(el("td", { text: row.san }), el("td", { text: fmt(row.G) }), el("td", { text: fmt(row.expected_cost) }),
      el("td", { text: fmt(row.epistemic) }), el("td", { text: fmt(row.future) }), el("td", { text: fmt(row.risk) }),
      el("td", { text: (row.evaluation >= 0 ? "+" : "") + fmt(row.evaluation, 2) }),
      el("td", {}, [outcomeBar(row.outcome)]), el("td", { text: fmt(row.q, 3) }));
    body.append(tr);
  }
  table.append(body);
  return table;
}

function decompositionChart(ranked) {
  // Differences from the minimum-G move: ΔG = Δcost − Δepistemic + Δfuture. Absolute
  // costs are near-equal across moves, so differences are what explain the choice.
  const rows = ranked.slice(0, 8);
  if (!rows.length) return el("p", { class: "hint", text: "No legal moves." });
  const base = rows[0];
  const width = 520;
  const rowHeight = 26;
  const left = 64;
  const right = 12;
  const height = rows.length * rowHeight + 34;
  const parts = rows.map((r) => ({
    san: r.san,
    cost: r.expected_cost - base.expected_cost,
    epistemic: -(r.epistemic - base.epistemic),
    future: r.future - base.future,
    g: r.G - base.G,
  }));
  const extent = Math.max(1e-6, ...parts.flatMap((p) => [p.cost, p.epistemic, p.future, p.g].map(Math.abs)));
  const plotWidth = width - left - right;
  const zero = left + plotWidth / 2;
  const scale = (plotWidth / 2) / extent;
  const svg = el("svg", { viewBox: `0 0 ${width} ${height}` });
  svg.append(el("line", { x1: zero, y1: 2, x2: zero, y2: height - 26, class: "axis" }));
  const bar = (value, y, h, cls, label) => el("rect", {
    x: Math.min(zero, zero + value * scale), y, width: Math.abs(value * scale), height: h, class: cls,
  }, [el("title", { text: `${label} ${value >= 0 ? "+" : ""}${fmt(value)}` })]);
  parts.forEach((p, i) => {
    const y = 4 + i * rowHeight;
    svg.append(el("text", { x: left - 6, y: y + 13, "text-anchor": "end", text: p.san }));
    svg.append(bar(p.cost, y, 7, "bar-cost", "Δ expected cost"));
    svg.append(bar(p.epistemic, y + 8, 5, "bar-epistemic", "− Δ epistemic"));
    if (Math.abs(p.future) > 1e-9) svg.append(bar(p.future, y + 14, 5, "bar-future", "Δ future"));
    const gx = zero + p.g * scale;
    svg.append(el("line", { x1: gx, y1: y - 1, x2: gx, y2: y + 20, class: "g-mark" },
      [el("title", { text: `ΔG +${fmt(p.g)}` })]));
  });
  svg.append(el("text", { x: zero, y: height - 10, "text-anchor": "middle", text: "0" }));
  svg.append(el("text", { x: width - right, y: height - 10, "text-anchor": "end", text: `+${fmt(extent, 2)}` }));
  svg.append(el("text", { x: left, y: height - 10, "text-anchor": "start", text: `−${fmt(extent, 2)}` }));
  const wrap = el("div");
  wrap.append(svg, el("div", { class: "legend" }, [
    el("span", {}, [el("i", { class: "key-cost" }), "Δ expected cost"]),
    el("span", {}, [el("i", { class: "key-epistemic" }), "− Δ epistemic"]),
    el("span", {}, [el("i", { class: "key-future" }), "Δ future (horizon 3)"]),
    el("span", { text: `| tick = ΔG vs ${base.san}` }),
  ]));
  return wrap;
}

function posteriorChart(beliefs, names) {
  const width = 520;
  const height = 180;
  const left = 34;
  const bottom = 24;
  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, role: "img",
    "aria-label": `Opponent-type posterior over ${beliefs.length - 1} observed moves` });
  for (const p of [0, 0.5, 1]) {
    const y = 8 + (1 - p) * (height - bottom - 8);
    svg.append(el("line", { x1: left, y1: y, x2: width - 8, y2: y, class: "grid" }));
    svg.append(el("text", { x: left - 6, y: y + 4, "text-anchor": "end", text: String(p) }));
  }
  const steps = Math.max(1, beliefs.length - 1);
  names.forEach((_, k) => {
    const points = beliefs.map((b, i) => {
      const x = left + (i / steps) * (width - left - 8);
      const y = 8 + (1 - b[k]) * (height - bottom - 8);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    svg.append(el("polyline", { points: points.join(" "), class: `line series-${k + 1}` }));
  });
  svg.append(el("text", { x: (width + left) / 2, y: height - 6, "text-anchor": "middle",
    text: "your moves observed" }));
  const last = beliefs[beliefs.length - 1] || [];
  const wrap = el("div");
  wrap.append(svg, el("div", { class: "legend" }, names.map((name, k) =>
    el("span", {}, [el("i", { class: `series-${k + 1}` }), `${name} ${last[k] !== undefined ? fmt(last[k], 2) : ""}`]))));
  return wrap;
}

// --------------------------------------------------------------------- play

const play = { state: null, selected: null, pending: null };

function playStatus(state) {
  if (state.outcome) {
    const who = state.outcome.winner ? `${state.outcome.winner} wins` : "draw";
    return `Game over: ${who} (${state.outcome.termination.replace(/_/g, " ")}).`;
  }
  if (state.turn === state.human_color) return `Your move (${state.human_color})${state.in_check ? " — check" : ""}.`;
  return "Agent is thinking…";
}

function renderPlay() {
  const state = play.state;
  if (!state) return;
  const legalFrom = new Map();
  for (const move of state.legal) {
    if (!legalFrom.has(move.from)) legalFrom.set(move.from, []);
    legalFrom.get(move.from).push(move);
  }
  const targets = new Set((legalFrom.get(play.selected) || []).map((m) => m.to));
  const lastUci = state.history.length ? state.history[state.history.length - 1].uci : null;
  renderBoard(document.getElementById("play-board"), state.board, {
    flipped: state.human_color === "black",
    selected: play.selected,
    targets,
    lastMove: lastUci ? [lastUci.slice(0, 2), lastUci.slice(2, 4)] : null,
    arrows: state.last_decision ? arrowsFor(state.last_decision.ranked) : [],
    onSquare: (name) => onPlaySquare(name, legalFrom),
    label: "Chess board; select a piece, then a target square",
  });
  document.getElementById("play-status").textContent = playStatus(state);
  const list = document.getElementById("play-moves");
  list.replaceChildren(...state.history.map((h) => el("li", { class: h.by, text: `${h.san}${h.by === "agent" ? " (agent)" : ""}` })));
  const chart = document.getElementById("play-chart");
  const table = document.getElementById("play-table");
  if (state.last_decision) {
    chart.replaceChildren(decompositionChart(state.last_decision.ranked));
    table.replaceChildren(decompositionTable(state.last_decision.ranked, state.last_decision.uci));
  } else {
    chart.replaceChildren();
    table.replaceChildren(el("p", { class: "hint", text: "The agent has not moved yet." }));
  }
  document.getElementById("play-posterior").replaceChildren(posteriorChart(state.beliefs, state.type_names));
}

async function submitMove(uci) {
  play.selected = null;
  document.getElementById("play-status").textContent = "Agent is thinking…";
  try {
    play.state = await api("POST", `/api/session/${play.state.id}/move`, { uci });
    document.getElementById("suggest-card").hidden = true;
  } catch (error) {
    toast(error.message);
  }
  renderPlay();
}

function onPlaySquare(name, legalFrom) {
  const state = play.state;
  if (!state || state.outcome || state.turn !== state.human_color) return;
  if (play.selected) {
    const candidates = (legalFrom.get(play.selected) || []).filter((m) => m.to === name);
    if (candidates.length === 1) { submitMove(candidates[0].uci); return; }
    if (candidates.length > 1) {
      play.pending = candidates;
      document.getElementById("promotion").hidden = false;
      document.querySelector("#promotion button").focus();
      return;
    }
  }
  play.selected = legalFrom.has(name) && play.selected !== name ? name : null;
  renderPlay();
}

async function newPlayGame() {
  const color = document.getElementById("play-color").value;
  const horizon = Number(document.getElementById("play-horizon").value);
  document.getElementById("play-status").textContent = "Starting…";
  try {
    play.state = await api("POST", "/api/session", { color, horizon });
    play.selected = null;
    document.getElementById("suggest-card").hidden = true;
  } catch (error) {
    toast(error.message);
  }
  renderPlay();
}

async function undoPlay() {
  if (!play.state) return;
  try { play.state = await api("POST", `/api/session/${play.state.id}/undo`, {}); } catch (error) { toast(error.message); }
  play.selected = null;
  renderPlay();
}

async function suggestPlay() {
  if (!play.state) return;
  try {
    const result = await api("POST", `/api/session/${play.state.id}/suggest`, {});
    document.getElementById("suggest-table").replaceChildren(decompositionTable(result.ranked, null));
    document.getElementById("suggest-card").hidden = false;
  } catch (error) { toast(error.message); }
}

async function exportPgn() {
  if (!play.state) return;
  try {
    const text = await api("GET", `/api/session/${play.state.id}/pgn`);
    const link = el("a", { href: URL.createObjectURL(new Blob([text], { type: "text/plain" })),
      download: "active_chessference_game.pgn" });
    document.body.append(link);
    link.click();
    link.remove();
  } catch (error) { toast(error.message); }
}

// ------------------------------------------------------------------ analyze

async function runAnalyze() {
  const fen = document.getElementById("analyze-fen").value.trim();
  const horizon = Number(document.getElementById("analyze-horizon").value);
  const table = document.getElementById("analyze-table");
  table.replaceChildren(el("p", { class: "hint", text: "Evaluating…" }));
  try {
    const result = await api("POST", "/api/analyze", { fen, horizon, top: 10 });
    renderBoard(document.getElementById("analyze-board"), result.board, {
      flipped: result.turn === "black", arrows: arrowsFor(result.ranked), label: "Analysis board",
    });
    document.getElementById("analyze-chart").replaceChildren(decompositionChart(result.ranked));
    table.replaceChildren(decompositionTable(result.ranked, result.ranked[0] ? result.ranked[0].uci : null));
  } catch (error) {
    table.replaceChildren();
    toast(error.message);
  }
}

// ------------------------------------------------------------------- models

function heatmap(values) {
  const matrix = values.length && Array.isArray(values[0]) ? values : [values];
  const rows = matrix.length;
  const cols = matrix[0].length;
  const flat = matrix.flat();
  const lo = Math.min(...flat);
  const hi = Math.max(...flat);
  const cell = Math.max(2, Math.min(18, Math.floor(480 / Math.max(rows, cols))));
  const svg = el("svg", { viewBox: `0 0 ${cols * cell} ${rows * cell}`, class: "heatmap", role: "img",
    "aria-label": `${rows} by ${cols} values from ${fmt(lo)} to ${fmt(hi)}` });
  matrix.forEach((row, i) => row.forEach((value, j) => {
    const t = hi > lo ? (value - lo) / (hi - lo) : 0.5;
    const shade = Math.round(245 - 200 * t);
    svg.append(el("rect", { x: j * cell, y: i * cell, width: cell, height: cell, class: "cell",
      fill: `rgb(${shade},${Math.round(shade * 0.92 + 10)},255)` }, [el("title", { text: `[${i}, ${j}] = ${value}` })]));
  }));
  svg.style.maxWidth = `${Math.min(480, cols * cell * 2)}px`;
  return svg;
}

function tensorView(tensor) {
  const box = el("div", { class: "card" });
  box.append(el("h3", { text: `${tensor.name} ${JSON.stringify(tensor.shape || [])}` }));
  if (tensor.error) { box.append(el("p", { text: tensor.error })); return box; }
  box.append(el("p", { class: "hint", text: `min ${fmt(tensor.min)} · max ${fmt(tensor.max)}` }));
  if (!tensor.values) { box.append(el("p", { class: "hint", text: "Too large to inline in the inspector." })); return box; }
  const shape = tensor.shape;
  if (shape.length <= 2) { box.append(heatmap(tensor.values)); return box; }
  const slices = shape[shape.length - 1];
  const select = el("select", { "aria-label": `${tensor.name} slice along the last axis` });
  for (let k = 0; k < slices; k += 1) select.append(el("option", { value: k, text: `[…, ${k}]` }));
  const holder = el("div");
  const draw = () => {
    const k = Number(select.value);
    const sliced = tensor.values.map((plane) => plane.map((row) => (Array.isArray(row) ? row[k] : row)));
    holder.replaceChildren(heatmap(sliced.map((r) => (Array.isArray(r[0]) ? r.map((x) => x[0]) : r))));
  };
  select.addEventListener("change", draw);
  box.append(el("label", {}, ["slice ", select]), holder);
  draw();
  return box;
}

async function showModel(name, button) {
  document.querySelectorAll("#model-list button").forEach((b) => b.removeAttribute("aria-current"));
  button.setAttribute("aria-current", "true");
  const detail = document.getElementById("model-detail");
  detail.replaceChildren(el("p", { class: "hint", text: "Loading…" }));
  try {
    const model = await api("GET", `/api/models/${encodeURIComponent(name)}`);
    const conformance = model.conformance.ok
      ? el("span", { class: "badge ok", text: "conformance ok" })
      : el("span", { class: "badge bad", text: "conformance failed" });
    const summary = el("article", { class: "card" }, [
      el("h2", { text: model.model_name }),
      el("p", {}, [conformance, ` ${model.family} · tier ${model.tier} · ${model.origin} · ${model.connections} connections`]),
      el("p", { class: "hint", text: `sha256 ${model.sha256}` }),
      el("p", { class: "hint", text: model.parser ? `parsed by ${model.parser.distribution} ${model.parser.version} @ ${model.parser.commit.slice(0, 12)}` : "" }),
      ...model.conformance.problems.map((p) => el("p", { text: `• ${p}` })),
    ]);
    const variables = el("table", {}, [
      el("thead", {}, [el("tr", {}, ["Variable", "Dimensions", "Type", "Ontology", "Comment"].map((h, i) => el("th", { text: h, class: i > 1 ? "text" : null })))]),
      el("tbody", {}, model.variables.map((v) => el("tr", {}, [
        el("td", { text: v.name }),
        el("td", { text: v.dimensions.map((d, i) => v.references[i] || d).join(" × ") }),
        el("td", { text: v.type, class: "text" }), el("td", { text: v.ontology || "", class: "text" }),
        el("td", { text: v.comment || "", class: "text" }),
      ]))),
    ]);
    const bindings = el("table", {}, [el("tbody", {}, Object.entries(model.bindings).map(([k, v]) =>
      el("tr", {}, [el("td", { text: `chess:${k}` }), el("td", { class: "text", text: v.length > 80 ? `${v.slice(0, 77)}…` : v })])))]);
    const params = el("table", {}, [el("tbody", {}, Object.entries(model.model_parameters).map(([k, v]) =>
      el("tr", {}, [el("td", { text: k }), el("td", { class: "text", text: v })])))]);
    detail.replaceChildren(
      summary,
      el("article", { class: "card" }, [el("h2", { text: `Variables (${model.variables.length})` }), el("div", { class: "table-wrap" }, [variables])]),
      el("article", { class: "card" }, [el("h2", { text: "Tensors (InitialParameterization)" }), ...model.tensors.map(tensorView)]),
      el("article", { class: "card" }, [el("h2", { text: "ModelParameters" }), el("div", { class: "table-wrap" }, [params])]),
      el("article", { class: "card" }, [el("h2", { text: "ChessBinding" }), el("div", { class: "table-wrap" }, [bindings])]),
      el("article", { class: "card" }, [el("details", {}, [el("summary", { text: "GNN source" }), el("pre", { class: "source", text: model.source })])]),
    );
  } catch (error) {
    detail.replaceChildren();
    toast(error.message);
  }
}

async function loadModels() {
  const list = document.getElementById("model-list");
  try {
    const { models } = await api("GET", "/api/models");
    list.replaceChildren(...models.map((m) => {
      const button = el("button", {}, [m.name, el("span", { class: "meta", text: `${m.family} · ${m.tier} · ${m.origin}` })]);
      button.addEventListener("click", () => showModel(m.name, button));
      return el("li", {}, [button]);
    }));
  } catch (error) { toast(error.message); }
}

// ----------------------------------------------------------------- hexapawn

const hexa = { state: null, selected: null };
const HEX_GLYPH = ["", "♟︎", "♟︎"];

function renderHex() {
  const state = hexa.state;
  if (!state) return;
  const container = document.getElementById("hex-board");
  const unit = 10;
  const flipped = state.agent_color === "white";
  const svg = el("svg", { viewBox: "0 0 30 30", role: "group", "aria-label": "Hexapawn board" });
  const targets = new Set(state.legal.filter((u) => u.slice(0, 2) === hexa.selected).map((u) => u.slice(2, 4)));
  for (let index = 0; index < 9; index += 1) {
    const file = index % 3;
    const rank = Math.floor(index / 3);
    const name = "abc"[file] + String(rank + 1);
    const x = (flipped ? 2 - file : file) * unit;
    const y = (flipped ? rank : 2 - rank) * unit;
    const code = state.board[index];
    const group = el("g", { tabindex: 0, role: "button", class: "sq",
      "aria-label": `${name} ${code === 1 ? "white pawn" : code === 2 ? "black pawn" : "empty"}` });
    group.append(el("rect", { x, y, width: unit, height: unit, class: (file + rank) % 2 ? "sq-light" : "sq-dark" }));
    if (hexa.selected === name) group.append(el("rect", { x, y, width: unit, height: unit, class: "sq-selected" }));
    if (targets.has(name)) group.append(el("circle", { cx: x + 5, cy: y + 5, r: 1.6, class: "sq-target" }));
    if (code) group.append(el("text", { x: x + 5, y: y + 5.4, class: `piece ${code === 1 ? "piece-white" : "piece-black"}`, text: HEX_GLYPH[code] }));
    const act = () => onHexSquare(name);
    group.addEventListener("click", act);
    group.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); act(); } });
    svg.append(group);
  }
  container.replaceChildren(svg);
  const status = state.winner ? `Game over: ${state.winner} wins.` : state.legal.length ? "Your move." : "Agent to move.";
  document.getElementById("hex-status").textContent = status;
  const table = document.getElementById("hex-table");
  if (state.g_table) {
    table.replaceChildren(el("p", { class: "hint", text: `state ${state.g_table.state}, step ${state.g_table.step}` }),
      el("table", {}, [
        el("thead", {}, [el("tr", {}, ["Slot", "Move", "G", "Q"].map((h) => el("th", { text: h })))]),
        el("tbody", {}, state.g_table.slots.map((s) => el("tr", {}, [
          el("td", { text: String(s.slot) }), el("td", { text: s.uci }), el("td", { text: fmt(s.G) }), el("td", { text: fmt(s.Q) }),
        ]))),
      ]));
  } else {
    table.replaceChildren(el("p", { class: "hint", text: "The agent has not moved yet." }));
  }
}

async function onHexSquare(name) {
  const state = hexa.state;
  if (!state || !state.legal.length) return;
  if (hexa.selected) {
    const uci = hexa.selected + name;
    if (state.legal.includes(uci)) {
      hexa.selected = null;
      try { hexa.state = await api("POST", `/api/hexapawn/${state.id}/move`, { uci }); } catch (error) { toast(error.message); }
      renderHex();
      return;
    }
  }
  hexa.selected = state.legal.some((u) => u.slice(0, 2) === name) && hexa.selected !== name ? name : null;
  renderHex();
}

async function newHexGame() {
  const color = document.getElementById("hex-color").value;
  try { hexa.state = await api("POST", "/api/hexapawn", { color }); hexa.selected = null; } catch (error) { toast(error.message); }
  renderHex();
}

// --------------------------------------------------------------------- tabs

function setupTabs() {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const activate = (tab) => {
    for (const other of tabs) {
      const selected = other === tab;
      other.setAttribute("aria-selected", String(selected));
      other.tabIndex = selected ? 0 : -1;
      document.getElementById(other.getAttribute("aria-controls")).hidden = !selected;
    }
    tab.focus();
    if (tab.id === "tab-models" && !document.querySelector("#model-list li")) loadModels();
    if (tab.id === "tab-hexapawn" && !hexa.state) newHexGame();
    if (tab.id === "tab-analyze" && !document.querySelector("#analyze-board svg")) runAnalyze();
  };
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => activate(tab));
    tab.addEventListener("keydown", (event) => {
      if (event.key === "ArrowRight") activate(tabs[(i + 1) % tabs.length]);
      if (event.key === "ArrowLeft") activate(tabs[(i - 1 + tabs.length) % tabs.length]);
    });
  });
}

document.addEventListener("DOMContentLoaded", () => {
  setupTabs();
  document.getElementById("play-new").addEventListener("click", newPlayGame);
  document.getElementById("play-undo").addEventListener("click", undoPlay);
  document.getElementById("play-suggest").addEventListener("click", suggestPlay);
  document.getElementById("play-pgn").addEventListener("click", exportPgn);
  document.getElementById("analyze-run").addEventListener("click", runAnalyze);
  document.getElementById("hex-new").addEventListener("click", newHexGame);
  document.querySelectorAll("#promotion button").forEach((button) => {
    button.addEventListener("click", () => {
      const piece = button.dataset.piece;
      const move = (play.pending || []).find((m) => m.promotion === piece);
      document.getElementById("promotion").hidden = true;
      play.pending = null;
      if (move) submitMove(move.uci);
    });
  });
  newPlayGame();
});
