# JAX Chess Lab

Live at https://yunianpan.com/chess-lab/ and on Hugging Face at https://huggingface.co/spaces/unionpan/jaxchess-lab.

Play against, watch and analyse the JAX Chess networks.
Everything runs in your browser, and nothing is sent to a server.
Pyodide runs the project's own rules engine, search and request handling in Python, so the page asks that engine for every legal move.
The network's forward pass runs in TensorFlow.js on WebAssembly, after the page checks that its outputs agree with the reference NumPy implementation; otherwise NumPy evaluates it.
It evaluates about 25 positions a second on a desktop CPU, so engine moves default to a 64-node search.
Analysis shows the network's move probabilities, the search visits and values, the principal variation, and how the choice changes with the search budget.
The first visit downloads about 23 MB, which the browser then caches.

Engines: Classical alpha-beta, teacher · resnet 10×128 · 3.4M params.

Model card and inference code: https://huggingface.co/unionpan/jaxchess-teacher-r10x128

This repository holds only the built site, made with `jaxchess export-static`; it is served by GitHub Pages.
