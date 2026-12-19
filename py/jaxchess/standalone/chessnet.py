"""Standalone inference for jaxchess policy-value networks, with NumPy and python-chess only.

The network reads a position from the side to move and returns logits over 4,168 actions
and a win/draw/loss estimate. Direct policy play takes the most probable legal move;
``Search`` adds PUCT tree search, which is how the published strength figures were made.

    python chessnet.py --fen "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    python chessnet.py --pgn game.pgn --nodes 256

Observation (8 x 8 x planes, square a1 = row 0 and column 0 after orientation):
ranks are mirrored when Black is to move so the side to move plays up the board; twelve
piece planes (own pawn, knight, bishop, rook, queen, king, then the opponent's) for the
current board and each of ``history - 1`` previous boards (most recent first, empty when
unavailable, oriented like the current board); a plane set when the position has occurred
before; own kingside, own queenside, opponent kingside and opponent queenside castling
rights; the en passant target if a legal en passant capture exists; the halfmove clock
divided by 100 and capped at 1; and a constant plane of ones.

Actions, in the oriented frame: ``from * 64 + to`` for every move (a pawn reaching the
last rank promotes to a queen), then 72 underpromotions numbered
``4096 + (file * 3 + direction) * 3 + piece`` for a pawn on the seventh rank of ``file``
moving to ``file + direction - 1`` with piece 0, 1, 2 = knight, bishop, rook.
"""

import argparse
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import chess
import chess.pgn
import numpy as np

POLICY_SIZE = 4168
UNDERPROMOTIONS = (chess.KNIGHT, chess.BISHOP, chess.ROOK)
DIRECTIONS = ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, -1), (-1, 1))
KNIGHT_JUMPS = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))
# Training maps centipawns to an expected score v = 2 / (1 + exp(-CP_SCALE * cp)) - 1.
CP_SCALE = 0.00368208


def action_index(move: chess.Move, turn: chess.Color) -> int:
    flip = 0 if turn == chess.WHITE else 56
    source, target = move.from_square ^ flip, move.to_square ^ flip
    if move.promotion in UNDERPROMOTIONS:
        file = source % 8
        direction = target % 8 - file + 1
        return 4096 + (file * 3 + direction) * 3 + UNDERPROMOTIONS.index(move.promotion)
    return source * 64 + target


def centipawns(value: float) -> int:
    """Map an expected score in [-1, 1] to centipawns on the logistic scale used in training."""
    value = min(max(value, -0.999), 0.999)
    return round(math.log((1 + value) / (1 - value)) / CP_SCALE)


def _conv_policy_map() -> np.ndarray:
    table = np.full(POLICY_SIZE, 64 * 73, dtype=np.int64)
    for action in range(4096):
        source, target = divmod(action, 64)
        dx, dy = target % 8 - source % 8, target // 8 - source // 8
        plane = None
        for index, (ux, uy) in enumerate(DIRECTIONS):
            distance = max(abs(dx), abs(dy))
            if distance and (dx, dy) == (ux * distance, uy * distance):
                plane = index * 7 + distance - 1
        if (dx, dy) in KNIGHT_JUMPS:
            plane = 56 + KNIGHT_JUMPS.index((dx, dy))
        if plane is not None:
            table[action] = source * 73 + plane
    for rest in range(72):
        file, direction, piece = rest // 9, (rest // 3) % 3, rest % 3
        table[4096 + rest] = (48 + file) * 73 + 64 + direction * 3 + piece
    return table


def _relu(x):
    return np.maximum(x, 0)


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _gelu(x):  # the tanh approximation, as in jax.nn.gelu
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def _softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def observe(board: chess.Board, history: int = 1) -> np.ndarray:
    """The [8, 8, planes] float32 observation of a board (with its move stack for history)."""
    turn = board.turn
    flip = 0 if turn == chess.WHITE else 56
    boards = [board.copy()]
    past = board.copy()
    for _ in range(history - 1):
        if past.move_stack:
            past.pop()
            boards.append(past.copy(stack=False))
        else:
            boards.append(None)
    planes = np.zeros((64, 12 * history + 8), np.float32)
    for index, snapshot in enumerate(boards):
        if snapshot is None:
            continue
        for square, piece in snapshot.piece_map().items():
            own = piece.color == turn
            planes[square ^ flip, index * 12 + (0 if own else 6) + piece.piece_type - 1] = 1
    extras = 12 * history
    planes[:, extras] = float(board.is_repetition(2))
    rights = (
        board.has_kingside_castling_rights(turn),
        board.has_queenside_castling_rights(turn),
        board.has_kingside_castling_rights(not turn),
        board.has_queenside_castling_rights(not turn),
    )
    planes[:, extras + 1 : extras + 5] = np.asarray(rights, np.float32)
    if board.ep_square is not None and board.has_legal_en_passant():
        planes[board.ep_square ^ flip, extras + 5] = 1
    planes[:, extras + 6] = min(board.halfmove_clock, 100) / 100
    planes[:, extras + 7] = 1
    return planes.reshape(8, 8, -1)


@dataclass
class Evaluation:
    moves: list[chess.Move]
    priors: np.ndarray  # policy over ``moves``
    value: float  # expected score for the side to move, in [-1, 1]
    wdl: np.ndarray | None  # win, draw, loss probabilities for the side to move

    def best(self) -> chess.Move:
        return self.moves[int(np.argmax(self.priors))]


class Network:
    def __init__(self, path: str | Path):
        with np.load(path, allow_pickle=False) as archive:
            header = json.loads(archive["__header__"].item())
            self.weights = {
                name: archive[name].astype(np.float32)
                for name in archive.files
                if name != "__header__"
            }
        if header.get("version") != 4:
            raise ValueError("expected a version 4 jaxchess checkpoint")
        self.config = header.pop("config")
        header.pop("version")
        self.metadata = header
        self.history = self.config["history"]
        self._conv_map = _conv_policy_map() if self.config["policy_head"] == "conv" else None

    # Layers ---------------------------------------------------------------------------

    def _w(self, name: str) -> np.ndarray:
        return self.weights[name]

    def _dense(self, x, name):
        return x @ self._w(f"{name}/w") + self._w(f"{name}/b")

    def _norm(self, x, name):
        mean = x.mean(-1, keepdims=True)
        var = np.square(x - mean).mean(-1, keepdims=True)
        return (x - mean) / np.sqrt(var + 1e-5) * self._w(f"{name}/scale") + self._w(f"{name}/bias")

    def _conv(self, x, name):
        w = self._w(f"{name}/w")  # [kh, kw, in, out]
        kh, kw = w.shape[:2]
        if kh % 2 == 0 or kw % 2 == 0:
            raise ValueError("only odd convolution kernels are supported")
        ph, pw = kh // 2, kw // 2
        padded = np.pad(x, ((0, 0), (ph, ph), (pw, pw), (0, 0)))
        out = np.zeros((*x.shape[:3], w.shape[-1]), np.float32)
        for i in range(kh):
            for j in range(kw):
                out += padded[:, i : i + 8, j : j + 8, :] @ w[i, j]
        return out

    # Forward pass ---------------------------------------------------------------------

    def _trunk(self, x):
        c = self.config
        batch = x.shape[0]
        if c["architecture"] == "resnet":
            h = _relu(self._norm(self._conv(x, "stem/conv"), "stem/norm"))
            for block in range(c["blocks"]):
                p = f"block{block}"
                y = _relu(self._norm(self._conv(h, f"{p}/conv1"), f"{p}/norm1"))
                y = self._norm(self._conv(y, f"{p}/conv2"), f"{p}/norm2")
                if c["squeeze_excitation"]:
                    pooled = y.mean(axis=(1, 2))
                    gate = self._dense(_relu(self._dense(pooled, f"{p}/se1")), f"{p}/se2")
                    scale, shift = np.split(gate, 2, axis=-1)
                    y = y * _sigmoid(scale)[:, None, None, :] + shift[:, None, None, :]
                h = _relu(h + y)
            return h.reshape(batch, 64, -1)
        if c["architecture"] == "transformer":
            h = self._dense(x.reshape(batch, 64, -1), "stem") + self._w("position")
            heads = c["heads"]
            for block in range(c["blocks"]):
                p = f"block{block}"
                qkv = self._dense(self._norm(h, f"{p}/norm1"), f"{p}/qkv")
                q, k, v = (part.reshape(batch, 64, heads, -1) for part in np.split(qkv, 3, axis=-1))
                logits = np.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(q.shape[-1])
                attended = np.einsum("bhqk,bkhd->bqhd", _softmax(logits), v).reshape(batch, 64, -1)
                h = h + self._dense(attended, f"{p}/out")
                ff = _gelu(self._dense(self._norm(h, f"{p}/norm2"), f"{p}/ff1"))
                h = h + self._dense(ff, f"{p}/ff2")
            return self._norm(h, "final_norm")
        h = _relu(self._dense(x.reshape(batch, -1), "stem"))
        for block in range(c["blocks"]):
            p = f"block{block}"
            h = h + self._dense(_relu(self._norm(h, f"{p}/norm")), f"{p}/dense")
        return _relu(h)

    def _policy(self, h):
        c = self.config
        batch = h.shape[0]
        if c["architecture"] == "mlp":
            return self._dense(h, "policy")
        if c["policy_head"] == "dense":
            reduced = _relu(self._dense(h, "policy/reduce"))
            return self._dense(reduced.reshape(batch, -1), "policy/dense")
        if c["policy_head"] == "conv":
            grid = h.reshape(batch, 8, 8, -1)
            y = _relu(self._norm(self._conv(grid, "policy/conv"), "policy/norm"))
            planes = self._conv(y, "policy/planes").reshape(batch, 64 * 73)
            planes = np.concatenate((planes, np.zeros((batch, 1), np.float32)), axis=1)
            return planes[:, self._conv_map]
        embedded = _relu(self._dense(h, "policy/embed"))
        query = self._dense(embedded, "policy/query")
        key = self._dense(embedded, "policy/key")
        regular = np.einsum("bfd,btd->bft", query, key) / math.sqrt(query.shape[-1])
        files = np.arange(8)
        rows = []
        for direction in (-1, 0, 1):
            targets = np.clip(56 + files + direction, 56, 63)
            base = regular[:, 48 + files, targets]
            offset = self._dense(key[:, targets], "policy/promotion")
            rows.append(base[:, :, None] + offset)
        under = np.stack(rows, axis=2).reshape(batch, 72)
        return np.concatenate((regular.reshape(batch, 4096), under), axis=1)

    def _value(self, h):
        batch = h.shape[0]
        if self.config["architecture"] == "mlp":
            hidden = _relu(self._dense(h, "value/hidden"))
        else:
            reduced = _relu(self._dense(h, "value/reduce")).reshape(batch, -1)
            hidden = _relu(self._dense(reduced, "value/hidden"))
        return self._dense(hidden, "value/out")

    def forward(self, features: np.ndarray):
        """Batched observations [B, 8, 8, planes] -> (logits [B, 4168], value [B], WDL or None)."""
        h = self._trunk(features.astype(np.float32))
        logits = self._policy(h)
        value_logits = self._value(h)
        if self.config["value_head"] == "wdl":
            wdl = _softmax(value_logits)
            return logits, wdl[:, 0] - wdl[:, 2], wdl
        return logits, np.tanh(value_logits[:, 0]), None

    def evaluate(self, board: chess.Board) -> Evaluation:
        logits, value, wdl = self.forward(observe(board, self.history)[None])
        moves = list(board.legal_moves)
        if not moves:
            return Evaluation([], np.zeros(0), float(value[0]), None if wdl is None else wdl[0])
        actions = [action_index(move, board.turn) for move in moves]
        return Evaluation(
            moves, _softmax(logits[0, actions]), float(value[0]), None if wdl is None else wdl[0]
        )


def terminal_value(board: chess.Board) -> float | None:
    """The result for the side to move if the game is over under automatic adjudication."""
    if board.is_checkmate():
        return -1.0
    if (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.is_repetition(3)
        or board.halfmove_clock >= 100
    ):
        return 0.0
    return None


@dataclass
class Node:
    prior: float
    visits: int = 0
    value_sum: float = 0.0  # from the perspective of the player who moved into this node
    children: dict = field(default_factory=dict)
    expanded: bool = False
    terminal: float | None = None


@dataclass
class SearchResult:
    move: chess.Move
    value: float  # search value for the side to move
    network_value: float
    pv: list[chess.Move]
    moves: list[chess.Move]
    priors: np.ndarray
    visits: np.ndarray
    q: np.ndarray
    nodes: int
    mate: int | None = None  # moves to a forced mate for the side to move, when proven


class Search:
    """Single-threaded PUCT with the settings used for the published results."""

    def __init__(self, network: Network, exploration: float = 1.5, fpu_reduction: float = 0.3):
        self.network = network
        self.exploration = exploration
        self.fpu_reduction = fpu_reduction

    def _expand(self, node: Node, board: chess.Board) -> float:
        node.expanded = True
        node.terminal = terminal_value(board)
        if node.terminal is not None:
            return node.terminal
        evaluation = self.network.evaluate(board)
        node.children = {
            move: Node(float(p)) for move, p in zip(evaluation.moves, evaluation.priors)
        }
        return evaluation.value

    def _select(self, node: Node) -> tuple[chess.Move, Node]:
        parent_q = -node.value_sum / node.visits if node.visits else 0.0
        explored = sum(child.prior for child in node.children.values() if child.visits)
        fpu = parent_q - self.fpu_reduction * math.sqrt(explored)
        root = math.sqrt(max(node.visits, 1))
        best, best_score = None, -math.inf
        for move, child in node.children.items():
            q = child.value_sum / child.visits if child.visits else fpu
            score = q + self.exploration * child.prior * root / (1 + child.visits)
            if score > best_score:
                best, best_score = (move, child), score
        return best

    @staticmethod
    def _choose(node: Node) -> chess.Move:
        def rank(item):
            child = item[1]
            q = child.value_sum / child.visits if child.visits else -2.0
            return (child.visits, q, child.prior)

        return max(node.children.items(), key=rank)[0]

    def run(self, board: chess.Board, nodes: int = 256) -> SearchResult:
        board = board.copy()
        root = Node(1.0)
        network_value = self._expand(root, board)
        root.visits, root.value_sum = 1, -network_value
        if root.terminal is not None:
            raise ValueError("the game is over")
        for move in root.children:
            board.push(move)
            mate = board.is_checkmate()
            board.pop()
            if mate:  # play an immediate mate without searching
                return self._result(root, network_value, mate=move)
        for _ in range(nodes - 1):
            node, path = root, [root]
            while node.expanded and node.terminal is None and node.children:
                move, node = self._select(node)
                board.push(move)
                path.append(node)
            value = node.terminal if node.expanded else self._expand(node, board)
            # ``value`` is for the side to move at the leaf; each node stores it for its mover.
            for depth, visited in enumerate(reversed(path)):
                visited.visits += 1
                visited.value_sum += -value if depth % 2 == 0 else value
            for _ in range(len(path) - 1):
                board.pop()
        return self._result(root, network_value)

    def _result(self, root: Node, network_value: float, mate: chess.Move | None = None):
        moves = list(root.children)
        children = [root.children[m] for m in moves]
        visits = np.array([c.visits for c in children])
        q = np.array([c.value_sum / c.visits if c.visits else np.nan for c in children])
        move = mate or self._choose(root)
        pv, node = [move], root.children[move]
        while mate is None and node.children and any(c.visits for c in node.children.values()):
            step = self._choose(node)
            pv.append(step)
            node = node.children[step]
        return SearchResult(
            move=move,
            value=1.0 if mate else -root.value_sum / root.visits,
            network_value=network_value,
            pv=pv,
            moves=moves,
            priors=np.array([c.prior for c in children]),
            visits=visits,
            q=q,
            nodes=root.visits,
            mate=1 if mate else None,
        )


def _describe(board: chess.Board, network: Network, nodes: int) -> dict:
    evaluation = network.evaluate(board)
    report = {
        "fen": board.fen(),
        "policy_move": board.san(evaluation.best()),
        "network_value": round(evaluation.value, 4),
        "network_cp": centipawns(evaluation.value),
        "top_policy": {
            board.san(evaluation.moves[i]): round(float(evaluation.priors[i]), 4)
            for i in np.argsort(-evaluation.priors)[:5]
        },
    }
    if evaluation.wdl is not None:
        report["network_wdl"] = dict(
            zip(("win", "draw", "loss"), (round(float(p), 4) for p in evaluation.wdl), strict=True)
        )
    if nodes > 1:
        result = Search(network).run(board, nodes)
        line = board.copy()
        pv = []
        for move in result.pv:
            pv.append(line.san(move))
            line.push(move)
        report.update(search_move=board.san(result.move), search_value=round(result.value, 4))
        if result.mate is not None:
            report["search_mate_in"] = result.mate
        else:
            report["search_cp"] = centipawns(result.value)
        report.update(nodes=result.nodes, pv=" ".join(pv))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default=str(Path(__file__).with_name("model.npz")))
    parser.add_argument("--fen", help="analyse one position (default: the initial position)")
    parser.add_argument("--pgn", help="analyse every position of the main line of a PGN file")
    parser.add_argument("--nodes", type=int, default=256, help="search nodes; 1 for policy only")
    args = parser.parse_args()
    network = Network(args.model)
    if args.pgn:
        game = chess.pgn.read_game(io.StringIO(Path(args.pgn).read_text()))
        board = game.board()
        for move in game.mainline_moves():
            if not board.is_game_over():
                print(json.dumps(_describe(board, network, args.nodes)))
            board.push(move)
        return
    board = chess.Board(args.fen) if args.fen else chess.Board()
    print(json.dumps(_describe(board, network, args.nodes), indent=2))


if __name__ == "__main__":
    main()
