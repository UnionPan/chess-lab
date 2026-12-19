"use strict";
// Runs the rules engine, the demo's request handling and the network in Pyodide. The network's
// forward pass moves to TensorFlow.js (net.js) when a backend agrees with NumPy's. The search
// reads every result synchronously, which rules out WebGPU here: in a worker its synchronous
// reads return zeros. The WebAssembly backend (XNNPACK with SIMD) is about 8x faster than NumPy.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/";
const TFJS = "https://cdn.jsdelivr.net/npm/@tensorflow/";
const TFJS_VERSION = "4.22.0";
importScripts(PYODIDE + "pyodide.js");

async function fetchOk(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`could not load ${url} (HTTP ${response.status})`);
  return response;
}

async function startAccelerator() {
  try {
    importScripts(
      `${TFJS}tfjs-core@${TFJS_VERSION}/dist/tf-core.min.js`,
      `${TFJS}tfjs-backend-wasm@${TFJS_VERSION}/dist/tf-backend-wasm.min.js`,
      "net.js",
    );
    tf.wasm.setWasmPaths(`${TFJS}tfjs-backend-wasm@${TFJS_VERSION}/dist/`);
    const backends = await accelerator.start(["wasm"]);
    return backends.length ? accelerator : null;
  } catch (error) {
    console.warn("TensorFlow.js unavailable; the network runs in NumPy:", error);
    return null;
  }
}

async function startPython() {
  postMessage({progress: "Loading Python in your browser…"});
  const pyodide = await loadPyodide({indexURL: PYODIDE});
  postMessage({progress: "Loading NumPy and python-chess…"});
  await pyodide.loadPackage(["numpy", "micropip"]);
  // 1.10.0 is the newest python-chess release published as a wheel, which Pyodide needs.
  await pyodide.pyimport("micropip").install("chess==1.10.0");
  return pyodide;
}

async function boot() {
  const [pyodide, fast] = await Promise.all([startPython(), startAccelerator()]);
  const manifest = await (await fetchOk("py/manifest.json")).json();
  for (const path of manifest.files) {
    const target = "/home/pyodide/" + path;
    pyodide.FS.mkdirTree(target.slice(0, target.lastIndexOf("/")));
    pyodide.FS.writeFile(target, await (await fetchOk("py/" + path)).text());
  }
  const models = {};
  for (const [name, model] of Object.entries(manifest.models)) {
    postMessage({progress: `Downloading the ${name} network (${model.megabytes} MB)…`});
    const bytes = new Uint8Array(await (await fetchOk(model.file)).arrayBuffer());
    models[name] = `/home/pyodide/${name}.npz`;
    pyodide.FS.writeFile(models[name], bytes);
  }
  postMessage({progress: "Checking the network against NumPy…"});
  pyodide.globals.set("MODELS", JSON.stringify(models));
  pyodide.globals.set("ACCELERATOR", fast);
  const handle = pyodide.runPython(`
import json
import sys
import traceback

sys.path.insert(0, "/home/pyodide")
from threading import Lock

from jaxchess.browser import respond
from jaxchess.standalone.inbrowser import engines

ENGINES = engines(json.loads(MODELS), ACCELERATOR)
LOCK = Lock()
BACKENDS = json.dumps({name: e.handle.backend for name, e in ENGINES.items() if e.kind == "neural"})


def handle(path, body):
    try:
        status, data = respond(ENGINES, LOCK, path, json.loads(body))
    except Exception as error:  # an engine bug: one line for the page, details for the console
        traceback.print_exc()
        status, data = 500, {"error": f"Engine error ({type(error).__name__}): {error}"}
    return json.dumps([status, data])


handle
`);
  postMessage({progress: "", backends: JSON.parse(pyodide.globals.get("BACKENDS"))});
  return handle;
}

const ready = boot();
ready.catch(error => {
  console.error(error);
  // A Python error's message is its whole traceback; its last line names the problem.
  const reason = String(error.message || error).trim().split("\n").pop();
  postMessage({progress: reason, failed: true});
});

onmessage = async ({data: {id, endpoint, body}}) => {
  let handle;
  try {
    handle = await ready;
  } catch (error) {
    return;  // the failure was reported once, and static.js rejects every request
  }
  try {
    const [status, data] = JSON.parse(handle("/api/" + endpoint, JSON.stringify(body)));
    postMessage({id, status, data});
  } catch (error) {
    postMessage({id, status: 500, data: {error: error.message}});
  }
};
