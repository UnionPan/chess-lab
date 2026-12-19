"""Local browser demo backed by the authoritative engine and optional neural search.

The rules engine validates every position and move; the browser only displays the legal
moves it is given. Several engines can be served at once: the classical alpha-beta search
and any number of neural checkpoints (version 4 networks with the device PUCT search, or
legacy networks with the Python search).
"""

import json
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from math import atanh, isnan
from pathlib import Path
from threading import Lock

import chess
import chess.pgn

from .engine import START_FEN, Game, Position
from .search import MATE, MATE_THRESHOLD, search
from .standalone.chessnet import centipawns

ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
API_PATHS = ("/api/state", "/api/analyze", "/api/pgn", "/api/sweep")
MAX_NODES = 4096
SWEEP = (0, 16, 64, 256, 1024)
LANES = 8


@dataclass(frozen=True)
class Engine:
    id: str
    label: str
    kind: str  # classical | neural | legacy
    handle: object = None


def checkpoint_spec(spec: str) -> tuple[str, Path]:
    """Parse ``NAME=PATH`` or a bare ``PATH`` (named after its file, or run, for best/latest)."""
    name, separator, path = spec.partition("=")
    if not separator:
        path = Path(spec)
        name = (path.parent.name if path.stem in ("best", "latest") else "") or path.stem
    if not name or not all(c.isalnum() or c in "-_." for c in name) or name == "classical":
        raise ValueError(f"invalid engine name {name!r}: use letters, digits, '-', '_' or '.'")
    return name, Path(path)


def load_engines(checkpoints: list[str]) -> dict[str, Engine]:
    engines = {"classical": Engine("classical", "Classical alpha-beta", "classical")}
    for spec in checkpoints:
        name, path = checkpoint_spec(spec)
        if name in engines:
            raise ValueError(f"engine name {name!r} is used twice")
        from .models import load, parameter_count

        try:
            checkpoint = load(path)
        except ValueError as error:
            if "version 4" not in str(error):
                raise
            from .network import load_checkpoint

            engines[name] = Engine(name, f"{name} (legacy)", "legacy", load_checkpoint(path))
            continue
        from .agent import NeuralAgent

        config = checkpoint.config
        size = parameter_count(checkpoint.params) / 1e6
        shape = f"{config.blocks}×{config.channels}"
        label = f"{name} · {config.architecture} {shape} · {size:.1f}M params"
        engines[name] = Engine(name, label, "neural", NeuralAgent(checkpoint))
    return engines


def _game(request: dict) -> tuple[Game, chess.Board, list[str]]:
    fen, moves = request.get("fen", START_FEN), request.get("moves", [])
    if not isinstance(fen, str) or not isinstance(moves, list) or len(moves) > 1000:
        raise ValueError("supply a FEN and at most 1000 coordinate moves")
    position = Position.from_fen(fen)
    initial = chess.Board(position.fen())
    if not initial.is_valid():
        raise ValueError("FEN must describe a valid standard chess position")
    game = Game(position)
    board = initial.copy()
    san = []
    for move in moves:
        if not isinstance(move, str) or game.result() is not None:
            raise ValueError("move follows an ended game or uses invalid notation")
        validated = game.position.parse_move(move)
        oracle_move = chess.Move.from_uci(move)
        san.append(board.san(oracle_move))
        game.push(validated)
        board.push(oracle_move)
    return game, board, san


def _state(game: Game, san: list[str], engines: dict[str, Engine]) -> dict:
    position = game.position
    result = game.result()
    return {
        "fen": position.fen(),
        "board": position.board,
        "turn": position.turn,
        "san": san,
        "check": position.in_check(),
        "models": [
            {"id": engine.id, "label": engine.label, "kind": engine.kind}
            for engine in engines.values()
        ],
        "legal": [] if result is not None else [move.uci() for move in position.legal_moves()],
        "result": {"winner": result.winner, "reason": result.reason}
        if result is not None
        else None,
    }


def _pgn(game: Game, board: chess.Board) -> str:
    record = chess.pgn.Game.from_board(board)
    result = game.result()
    record.headers["Result"] = (
        "*" if result is None else {1: "1-0", -1: "0-1", 0: "1/2-1/2"}[result.winner]
    )
    return record.accept(chess.pgn.StringExporter(headers=True, variations=False, comments=False))


def _line(board: chess.Board, moves: list[str]) -> list[str]:
    board = board.copy(stack=False)
    names = []
    for uci in moves:
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            break
        names.append(board.san(move))
        board.push(move)
    return names


def _nodes(value, *, allow_zero: bool) -> int:
    if type(value) is not int or not (0 if allow_zero else 1) <= value <= MAX_NODES:
        raise ValueError(f"nodes must be an integer between {int(not allow_zero)} and {MAX_NODES}")
    return value


def analyze(engine: Engine, game: Game, board: chess.Board, nodes: int, lock: Lock) -> dict:
    """One analysis in a single response format for every engine kind."""
    if engine.kind == "classical":
        result = search(game, depth=64, nodes=max(1, nodes))
        mate = None
        if abs(result.score) >= MATE_THRESHOLD:
            moves = (MATE - abs(result.score) + 1) // 2
            mate = moves if result.score > 0 else -moves
        pv = [move.uci() for move in result.pv]
        move = result.move.uci() if result.move else None
        return {
            "engine": engine.id,
            "kind": engine.kind,
            "move": move,
            "san": _line(board, [move])[0] if move else None,
            "pv": pv,
            "pv_san": _line(board, pv),
            "nodes": result.nodes,
            "depth": result.depth,
            "centipawns": result.score if mate is None else None,
            "mate": mate,
            "actions": [],
        }
    if engine.kind == "legacy":
        from .mcts import analyze as legacy
        from .network import VALUE_SCALE

        with lock:
            result = legacy(game, engine.handle, max(1, nodes))
        pv = [move.uci() for move in result.pv]
        return {
            "engine": engine.id,
            "kind": engine.kind,
            "move": result.move.uci() if result.move else None,
            "san": _line(board, [result.move.uci()])[0] if result.move else None,
            "pv": pv,
            "pv_san": _line(board, pv),
            "nodes": result.nodes,
            "depth": result.depth,
            "value": result.search_value,
            "network_value": result.network_value,
            "centipawns": None
            if result.mate
            else round(VALUE_SCALE * atanh(max(-0.999, min(0.999, result.search_value)))),
            "mate": result.mate,
            "actions": [
                {
                    "move": move.uci(),
                    "san": board.san(chess.Move.from_uci(move.uci())),
                    "policy": float(prior),
                    "visits": int(visits),
                    "q": None,
                }
                for move, prior, visits in zip(result.moves, result.priors, result.visits)
            ],
        }
    agent = engine.handle
    with lock:
        if nodes == 0:
            result = agent.policy([game])[0]
        else:
            result = agent.think(game, nodes=nodes, lanes=min(LANES, nodes), chunk=64)
    pv = [move.uci() for move in result.pv]
    return {
        "engine": engine.id,
        "kind": engine.kind,
        "move": result.move.uci(),
        "san": board.san(chess.Move.from_uci(result.move.uci())),
        "pv": pv,
        "pv_san": _line(board, pv),
        "nodes": result.nodes,
        "depth": result.depth,
        "value": result.value,
        "network_value": result.network_value,
        "centipawns": centipawns(result.value),
        "mate": 1 if result.mate else None,
        "seconds": result.seconds,
        "actions": [
            {
                "move": move.uci(),
                "san": board.san(chess.Move.from_uci(move.uci())),
                "policy": float(prior),
                "visits": int(visits),
                "q": None if isnan(q) else float(q),
            }
            for move, prior, visits, q in zip(
                result.moves, result.priors, result.visits, result.q, strict=True
            )
        ],
    }


def sweep(engine: Engine, game: Game, board: chess.Board, lock: Lock) -> list[dict]:
    """The chosen move and evaluation as the search budget grows."""
    budgets = SWEEP if engine.kind == "neural" else (16, 64, 256, 1024, 4096)
    rows = []
    for nodes in budgets:
        result = analyze(engine, game, board, nodes, lock)
        ranked = sorted(result["actions"], key=lambda a: (-a["visits"], -a["policy"]))
        rows.append(
            {
                "nodes": nodes,
                "move": result["move"],
                "san": result["san"],
                "value": result.get("value"),
                "centipawns": result.get("centipawns"),
                "mate": result.get("mate"),
                "alternatives": [action["san"] for action in ranked[1:3]],
            }
        )
    return rows


def warm_up(engines: dict[str, Engine]) -> None:
    for engine in engines.values():
        if engine.kind == "neural":
            print(f"Compiling search for {engine.id}…", flush=True)
            engine.handle.policy([Game()])
            # One call compiles every chunk size the request budgets use (powers of two).
            engine.handle.think(Game(), nodes=LANES * 127, lanes=LANES, chunk=64)


def respond(engines: dict[str, Engine], lock: Lock, path: str, body) -> tuple[int, dict]:
    """Answer one API request; shared by the HTTP server and the in-browser build."""
    if path not in API_PATHS:
        return 404, {"error": "Unknown endpoint"}
    try:
        if not isinstance(body, dict):
            raise TypeError("request must be a JSON object")
        game, board, san = _game(body)
        if path == "/api/state":
            return 200, _state(game, san, engines)
        if path == "/api/pgn":
            return 200, {"pgn": _pgn(game, board)}
        if game.result() is not None:
            raise ValueError("the game is over")
        name = body.get("model")
        if not isinstance(name, str) or name not in engines:
            raise ValueError(f"model must be one of: {', '.join(engines)}")
        engine = engines[name]
        if path == "/api/sweep":
            return 200, {"rows": sweep(engine, game, board, lock)}
        nodes = _nodes(body.get("nodes", 128), allow_zero=engine.kind == "neural")
        return 200, analyze(engine, game, board, nodes, lock)
    except (TypeError, ValueError, UnicodeError) as error:
        return 400, {"error": str(error)}


def make_handler(engines: dict[str, Engine]) -> type[BaseHTTPRequestHandler]:
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, data: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, response: dict, status: int = 200) -> None:
            self._send(json.dumps(response).encode(), "application/json; charset=utf-8", status)

        def log_message(self, format, *args) -> None:
            return  # keep the console for the server address and errors

        def do_GET(self) -> None:
            if self.path not in ASSETS:
                self._json({"error": "Page not found"}, 404)
                return
            name, content_type = ASSETS[self.path]
            self._send(files("jaxchess").joinpath("web", name).read_bytes(), content_type)

        def do_POST(self) -> None:
            if self.path not in API_PATHS:
                self._json({"error": "Unknown endpoint"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 32768:
                    raise ValueError("request body must be between 1 and 32768 bytes")
                body = json.loads(self.rfile.read(length))
            except (TypeError, ValueError, UnicodeError) as error:
                self._json({"error": str(error)}, 400)
                return
            status, response = respond(engines, lock, self.path, body)
            self._json(response, status)

    return Handler


def serve(checkpoints: list[str], host: str, port: int) -> None:
    engines = load_engines(checkpoints)
    warm_up(engines)
    with ThreadingHTTPServer((host, port), make_handler(engines)) as server:
        print(f"Chess Lab running at http://{host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
