"use strict";

const startFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const files = "abcdefgh";
const pieces = ["", "♟", "♞", "♝", "♜", "♛", "♚"];
const pieceNames = ["", "pawn", "knight", "bishop", "rook", "queen", "king"];
const colors = {1: "White", "-1": "Black"};
const field = id => document.getElementById(id);

let fen = startFen;
let moves = [];
let state = null;
let mode = "play";
let orientation = 1;
let selected = null;
let watching = false;
let busy = false;
let revision = 0;
let engines = {};

function node(tag, content, className) {
  const element = document.createElement(tag);
  if (content !== undefined) element.textContent = content;
  if (className) element.className = className;
  return element;
}

function message(text = "", error = false) {
  field("message").textContent = text;
  field("message").classList.toggle("error", error);
}

async function api(endpoint, body) {
  // The in-browser build (static.js) answers requests from a Web Worker instead of a server.
  if (window.chessLabApi) return window.chessLabApi(endpoint, body);
  const response = await fetch("api/" + endpoint, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Request failed");
  return result;
}

function coordinate(square) {
  return files[square % 8] + (Math.floor(square / 8) + 1);
}

function engineFor(turn) {
  return mode === "watch" && turn === -1 ? field("model-black").value : field("model").value;
}

function activeEngines() {
  return mode === "watch" ? [field("model").value, field("model-black").value] : [field("model").value];
}

function signed(value, digits) {
  return (value > 0 ? "+" : value < 0 ? "−" : "") + Math.abs(value).toFixed(digits);
}

function evaluation(result) {
  if (result.mate) {
    const winner = result.mate > 0 ? state.turn : -state.turn;
    return colors[winner] + " mates in " + Math.abs(result.mate);
  }
  if (result.centipawns === null || result.centipawns === undefined) return "—";
  return signed(result.centipawns * state.turn / 100, 2);
}

function numbered(sans) {
  let number = Number(state.fen.split(" ")[5]);
  return sans.map((san, index) => {
    const white = (state.turn === 1) === (index % 2 === 0);
    const text = white ? number + ". " + san : index === 0 ? number + "… " + san : san;
    if (!white) number += 1;
    return text;
  }).join(" ");
}

function sideCanMove() {
  return state && !state.result && !busy
    && (mode === "study" || (mode === "play" && state.turn === Number(field("color").value)));
}

function render() {
  field("watch").hidden = mode !== "watch";
  field("watch").disabled = !state || !!state.result;
  field("watch").textContent = watching ? "Pause match" : "Start match";
  field("color-field").hidden = mode !== "play";
  field("undo").disabled = moves.length === 0;
  field("analyze").disabled = busy || !state || !!state.result;
  field("sweep").disabled = busy || !state || !!state.result;
  field("model-label").textContent = mode === "watch" ? "White engine" : "Engine";
  field("black-field").hidden = mode !== "watch";
  const policyOnly = field("nodes").querySelector('option[value="0"]');
  policyOnly.disabled = !activeEngines().every(id => engines[id] === "neural");
  if (policyOnly.disabled && field("nodes").value === "0") field("nodes").value = "256";
  if (!state) return;

  const status = state.result
    ? (state.result.winner ? colors[state.result.winner] + " wins" : "Draw") + " · " + state.result.reason
    : colors[state.turn] + " to move" + (state.check ? " · check" : "");
  field("turn").textContent = status;
  const possible = selected ? state.legal.filter(move => move.startsWith(selected)) : [];
  const board = document.createDocumentFragment();
  for (let row = 0; row < 8; row++) {
    for (let column = 0; column < 8; column++) {
      const square = orientation > 0 ? 56 - row * 8 + column : row * 8 + 7 - column;
      const name = coordinate(square);
      const value = state.board[square];
      const cell = node("button", undefined, "square");
      cell.type = "button";
      cell.dataset.square = name;
      cell.classList.toggle("dark", (row + column) % 2 === 1);
      cell.classList.toggle("selected", name === selected);
      const last = moves.at(-1);
      cell.classList.toggle("last", !!last && (last.startsWith(name) || last.slice(2, 4) === name));
      const legal = possible.some(move => move.slice(2, 4) === name);
      cell.classList.toggle("legal", legal);
      cell.classList.toggle("capture", legal && value !== 0);
      cell.setAttribute("aria-label", name + (value ? " " + colors[Math.sign(value)] + " " + pieceNames[Math.abs(value)] : ""));
      if (value) cell.append(node("span", pieces[Math.abs(value)], "piece " + (value > 0 ? "white" : "black")));
      if (column === 0) cell.append(node("span", name[1], "coordinate rank"));
      if (row === 7) cell.append(node("span", name[0], "coordinate file"));
      board.append(cell);
    }
  }
  const focus = document.activeElement?.dataset?.square;
  field("board").replaceChildren(board);
  if (focus) field("board").querySelector('[data-square="' + focus + '"]')?.focus();

  const history = [];
  const [, turn, , , , number] = fen.split(" ");
  const offset = turn === "b" && state.san.length ? 1 : 0;
  for (let index = 0; index < state.san.length + offset; index += 2) {
    const row = node("li");
    row.append(node("span", Number(number) + index / 2 + ".", "number"),
      node("span", state.san[index - offset] || "…"), node("span", state.san[index + 1 - offset] || ""));
    history.push(row);
  }
  field("history").replaceChildren(...(history.length ? history : [node("li", "No moves played", "empty")]));
  field("history").scrollTop = field("history").scrollHeight;
}

async function updatePosition(nextFen, nextMoves, {resume = true} = {}) {
  const version = ++revision;
  busy = true;
  selected = null;
  render();
  try {
    const updated = await api("state", {fen: nextFen, moves: nextMoves});
    if (revision !== version) return;
    fen = nextFen;
    moves = nextMoves;
    state = updated;
    if (updated.result) watching = false;
    if (updated.models.map(model => model.id).join() !== Object.keys(engines).join()) {
      engines = Object.fromEntries(updated.models.map(model => [model.id, model.kind]));
      const preferred = updated.models.find(model => model.kind === "neural")
        || updated.models.find(model => model.kind === "legacy") || updated.models[0];
      for (const id of ["model", "model-black"]) {
        field(id).replaceChildren(...updated.models.map(model => {
          const option = node("option", model.label);
          option.value = model.id;
          return option;
        }));
        field(id).value = preferred.id;
      }
    }
    field("analysis-panel").hidden = true;
    message();
  } catch (error) {
    if (revision === version) message(error.message, true);
    resume = false;
  } finally {
    if (revision === version) {
      busy = false;
      render();
      if (resume) scheduleEngine();
    }
  }
}

function scheduleEngine() {
  if (busy || !state || state.result) return;
  if (mode === "watch" && watching || mode === "play" && state.turn !== Number(field("color").value)) {
    const version = revision;
    setTimeout(() => {
      if (revision === version && !busy) analyze(true);
    }, 180);
  }
}

function showPanel(sweeping) {
  field("scores").hidden = sweeping;
  field("pv").hidden = sweeping;
  field("sweep-table").hidden = !sweeping;
  if (sweeping) field("policy-table").hidden = true;
  field("analysis-panel").hidden = false;
}

function showAnalysis(result) {
  const rows = [];
  const add = (label, value) => rows.push(node("dt", label), node("dd", value));
  add("Best move", result.san || "—");
  add("Evaluation", evaluation(result));
  if (typeof result.value === "number") add("Search value", signed(result.value * state.turn, 3));
  if (typeof result.network_value === "number") {
    add("Network value", signed(result.network_value * state.turn, 3));
  }
  add("Nodes", result.nodes.toLocaleString());
  add("Depth", result.depth);
  if (result.seconds) add("Time", Math.round(result.seconds * 1000).toLocaleString() + " ms");
  field("scores").replaceChildren(...rows);
  field("pv").textContent = numbered(result.pv_san);
  const policy = (result.actions || []).toSorted((a, b) => b.visits - a.visits || b.policy - a.policy);
  field("policy-table").hidden = policy.length === 0;
  field("policy").replaceChildren(...policy.map(action => {
    const row = node("tr");
    row.append(node("td", action.san), node("td", (action.policy * 100).toFixed(1) + "%"),
      node("td", action.visits.toLocaleString()), node("td", action.q === null ? "—" : signed(action.q * state.turn, 2)));
    return row;
  }));
  showPanel(false);
}

async function compareBudgets() {
  if (busy || !state || state.result) return;
  const version = ++revision;
  busy = true;
  message("Comparing search budgets…");
  render();
  try {
    const {rows} = await api("sweep", {fen, moves, model: engineFor(state.turn)});
    if (revision !== version) return;
    field("sweep-rows").replaceChildren(...rows.map(entry => {
      const row = node("tr");
      row.append(node("td", entry.nodes ? entry.nodes.toLocaleString() : "Policy"), node("td", entry.san),
        node("td", evaluation(entry)), node("td", entry.alternatives.join(", ") || "—"));
      return row;
    }));
    showPanel(true);
    message();
  } catch (error) {
    if (revision === version) message(error.message, true);
  } finally {
    if (revision === version) {
      busy = false;
      render();
    }
  }
}

async function analyze(play) {
  if (busy || !state || state.result) return;
  const version = ++revision;
  busy = true;
  message("Engine thinking…");
  render();
  try {
    const result = await api("analyze", {fen, moves, model: engineFor(state.turn), nodes: Number(field("nodes").value)});
    if (revision !== version) return;
    if (play && result.move) {
      await updatePosition(fen, [...moves, result.move]);
    } else {
      showAnalysis(result);
      message();
    }
  } catch (error) {
    if (revision === version) message(error.message, true);
  } finally {
    if (revision === version) {
      busy = false;
      render();
    }
  }
}

field("board").addEventListener("click", event => {
  const square = event.target.closest(".square")?.dataset.square;
  if (!square || !sideCanMove()) return;
  const options = state.legal.filter(move => move.startsWith(selected + square));
  if (options.length > 1) {
    const dialog = field("promotion");
    dialog.returnValue = "";
    dialog.showModal();
    dialog.addEventListener("close", () => {
      const move = options.find(candidate => candidate.endsWith(dialog.returnValue));
      if (move) updatePosition(fen, [...moves, move]);
    }, {once: true});
  } else if (options.length) {
    updatePosition(fen, [...moves, options[0]]);
  } else {
    selected = square !== selected && state.legal.some(move => move.startsWith(square)) ? square : null;
    render();
  }
});

document.querySelectorAll("[data-mode]").forEach(button => button.addEventListener("click", () => {
  mode = button.dataset.mode;
  watching = false;
  revision++;
  busy = false;
  selected = null;
  message();
  document.querySelectorAll("[data-mode]").forEach(tab => tab.setAttribute("aria-pressed", String(tab === button)));
  render();
  scheduleEngine();
}));
field("watch").addEventListener("click", () => {
  watching = !watching;
  if (!watching) {
    revision++;
    busy = false;
    message();
  }
  render();
  scheduleEngine();
});
field("analyze").addEventListener("click", () => analyze(false));
field("sweep").addEventListener("click", compareBudgets);
field("model").addEventListener("change", render);
field("model-black").addEventListener("change", render);
field("color").addEventListener("change", () => {
  orientation = Number(field("color").value);
  revision++;
  busy = false;
  selected = null;
  render();
  scheduleEngine();
});
field("flip").addEventListener("click", () => { orientation *= -1; render(); });
field("reset").addEventListener("click", () => { watching = false; updatePosition(startFen, []); });
field("undo").addEventListener("click", () => {
  watching = false;
  const humanTurn = state?.turn === Number(field("color").value);
  const count = mode === "play" && humanTurn ? 2 : 1;
  updatePosition(fen, moves.slice(0, Math.max(0, moves.length - count)), {resume: false});
});
field("fen-form").addEventListener("submit", event => {
  event.preventDefault();
  watching = false;
  updatePosition(field("fen").value.trim(), []);
});
field("export").addEventListener("click", async () => {
  try {
    const {pgn} = await api("pgn", {fen, moves});
    const url = URL.createObjectURL(new Blob([pgn], {type: "application/x-chess-pgn"}));
    const link = node("a");
    link.href = url;
    link.download = "chess-lab.pgn";
    link.click();
    URL.revokeObjectURL(url);
  } catch (error) {
    message(error.message, true);
  }
});

field("fen").value = startFen;
updatePosition(startFen, []);
