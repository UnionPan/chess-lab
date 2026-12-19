"""The standalone NumPy network behind the demo's engine interface, without JAX.

The browser build runs this module, the rules engine and the demo's request handling in
Pyodide, so the page keeps the same engine as its authority on legality. NumPy is slow there,
so the network's forward pass can run in an accelerator (TensorFlow.js, see web/static/net.js),
which is only used after its outputs agree with NumPy's.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import chess
import numpy as np

from ..browser import Engine
from .chessnet import POLICY_SIZE, Network, Search, observe

# Positions that exercise castling rights, every piece type and the underpromotion logits.
PROBES = (
    chess.STARTING_FEN,
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1B1PPP/R2QKB1R w KQ - 0 9",
    "8/1P4k1/8/8/8/8/5pK1/8 b - - 0 1",
)
TOLERANCE = 1e-3  # largest accepted difference from NumPy in any logit or value


class AcceleratedNetwork(Network):
    """A network whose forward pass runs in ``accelerator`` on one of its backends.

    The accelerator provides ``use(backend)``, ``load(config_json, names, arrays, conv_map)``
    returning a handle, and ``forward(handle, features, logits, values, wdl)``, which writes
    into the three output arrays. ``difference`` is how far it is from NumPy on PROBES.
    """

    def __init__(self, path: str | Path, accelerator, backend: str) -> None:
        super().__init__(path)
        accelerator.use(backend)
        names = sorted(self.weights)
        conv_map = None if self._conv_map is None else self._conv_map.astype(np.int32)
        arrays = [self.weights[name] for name in names]
        self.handle = accelerator.load(json.dumps(self.config), names, arrays, conv_map)
        self.accelerator = accelerator
        self.backend = backend
        features = np.stack([observe(chess.Board(fen), self.history) for fen in PROBES])
        expected, fast = super().forward(features), self.forward(features)
        self.difference = max(
            float(np.abs(want - got).max())
            for want, got in zip(expected, fast, strict=True)
            if want is not None
        )

    def forward(self, features: np.ndarray):
        features = np.ascontiguousarray(features, np.float32)
        logits = np.empty((len(features), POLICY_SIZE), np.float32)
        values = np.empty(len(features), np.float32)
        wdl = np.empty((len(features), 3), np.float32)
        self.accelerator.forward(self.handle, features, logits, values, wdl)
        return logits, values, wdl if self.config["value_head"] == "wdl" else None


def fastest(path: str | Path, accelerator=None) -> Network:
    """The network on the first accelerator backend that agrees with NumPy, else NumPy's."""
    for backend in [] if accelerator is None else list(accelerator.backends()):
        try:
            network = AcceleratedNetwork(path, accelerator, backend)
        # A backend can fail on some devices, and JavaScript errors arrive as Pyodide's
        # JsException, which only exists in the browser. NumPy always works.
        except Exception as error:  # noqa: BLE001
            print(f"{backend} unavailable for {path}: {error}", file=sys.stderr)
            continue
        if network.difference <= TOLERANCE:
            return network
        print(
            f"{backend} differs from NumPy by {network.difference:.2g}; not used", file=sys.stderr
        )
    return Network(path)


@dataclass
class Analysis:
    """The fields of ``jaxchess.agent.Analysis`` that the demo reads."""

    move: chess.Move
    value: float
    network_value: float
    moves: list[chess.Move]
    priors: np.ndarray
    visits: np.ndarray
    q: np.ndarray
    pv: list[chess.Move]
    nodes: int
    depth: int
    mate: bool
    seconds: float


def board_of(game) -> chess.Board:
    """The python-chess board of a game, with its moves so repetitions are seen."""
    board = chess.Board(game.start)
    for move in game.moves:
        board.push_uci(move)
    return board


class NumpyAgent:
    """``policy`` and ``think`` with the same results as the device agent's interface."""

    def __init__(self, network: Network) -> None:
        self.network = network
        self.searcher = Search(network)
        self.backend = getattr(network, "backend", "numpy")

    def policy(self, games: list) -> list[Analysis]:
        analyses = []
        for game in games:
            started = perf_counter()
            evaluation = self.network.evaluate(board_of(game))
            best = evaluation.best()
            count = len(evaluation.moves)
            analyses.append(
                Analysis(
                    move=best,
                    value=evaluation.value,
                    network_value=evaluation.value,
                    moves=evaluation.moves,
                    priors=evaluation.priors,
                    visits=np.zeros(count, np.int64),
                    q=np.full(count, np.nan),
                    pv=[best],
                    nodes=1,
                    depth=1,
                    mate=False,
                    seconds=perf_counter() - started,
                )
            )
        return analyses

    def think(self, game, nodes: int, **_device_options) -> Analysis:
        """Search ``nodes`` nodes; lane and chunk options of the device search do not apply."""
        started = perf_counter()
        result = self.searcher.run(board_of(game), nodes)
        return Analysis(
            move=result.move,
            value=result.value,
            network_value=result.network_value,
            moves=result.moves,
            priors=result.priors,
            visits=result.visits,
            q=result.q,
            pv=result.pv,
            nodes=result.nodes,
            depth=len(result.pv),
            mate=result.mate is not None,
            seconds=perf_counter() - started,
        )


def label(name: str, network: Network) -> str:
    config = network.config
    size = sum(weight.size for weight in network.weights.values()) / 1e6
    return f"{name} · {config['architecture']} {config['blocks']}×{config['channels']} · {size:.1f}M params"


def engines(models: dict[str, str | Path], accelerator=None) -> dict[str, Engine]:
    """The classical engine plus one in-browser neural engine per named model file."""
    found = {"classical": Engine("classical", "Classical alpha-beta", "classical")}
    for name, path in models.items():
        network = fastest(path, accelerator)
        found[name] = Engine(name, label(name, network), "neural", NumpyAgent(network))
    return found
