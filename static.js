"use strict";
// In-browser build: the engine runs in a Web Worker (worker.js) with Pyodide, and app.js
// sends its requests here instead of to a server.
(() => {
  const worker = new Worker("worker.js");
  const pending = new Map();
  const names = {wasm: "WebAssembly", numpy: "NumPy"};
  let next = 0;
  let failure = null;

  // The in-browser network evaluates about 25 positions a second, so engine moves default to
  // a 64-node search (a few seconds) rather than the server's 256.
  document.getElementById("nodes").value = "64";

  // A card over the board until the first position is drawn: app.js replaces the board's
  // children then, which removes it.
  const card = document.createElement("div");
  card.className = "board-loading";
  card.setAttribute("role", "status");
  const title = document.createElement("strong");
  title.textContent = "Starting the engine in your browser";
  const step = document.createElement("span");
  card.append(title, step);
  document.getElementById("board").append(card);

  function fail(reason) {
    // The card on the board shows the reason; requests fail with a short status line.
    failure = new Error("The engine could not start.");
    for (const request of pending.values()) request.reject(failure);
    pending.clear();
    title.textContent = "The engine could not start";
    step.textContent = reason;
    card.classList.add("error");
  }

  function describe(backends) {
    const where = Object.entries(backends)
      .map(([model, backend]) => `the ${model} network on ${names[backend] || backend}`)
      .join(", ");
    const note = document.createElement("footer");
    note.className = "runtime";
    note.textContent = "Everything runs in your browser: the rules engine and search in Python "
      + `(Pyodide)${where ? `, ${where}` : ""}. Nothing is sent to a server.`;
    document.body.append(note);
  }

  worker.onmessage = ({data}) => {
    if ("progress" in data) {
      if (data.failed) fail(data.progress);
      else if (data.progress) step.textContent = data.progress;
      if (data.backends) describe(data.backends);
      return;
    }
    const request = pending.get(data.id);
    if (!request) return;
    pending.delete(data.id);
    if (data.status === 200) request.resolve(data.data);
    else request.reject(new Error(data.data.error || "Request failed"));
  };
  worker.onerror = event => fail(event.message || "The engine stopped unexpectedly.");

  window.chessLabApi = (endpoint, body) => new Promise((resolve, reject) => {
    if (failure) {
      reject(failure);
      return;
    }
    const id = next++;
    pending.set(id, {resolve, reject});
    worker.postMessage({id, endpoint, body});
  });
})();
