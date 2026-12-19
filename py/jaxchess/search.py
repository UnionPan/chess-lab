"""Classical alpha-beta search for play and training targets."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import chain
from time import monotonic

from .engine import BISHOP, KING, KNIGHT, PAWN, QUEEN, ROOK, WHITE, Game, Move, Position, outcome

MATE = 30_000
MATE_THRESHOLD = 29_000
VALUES = (0, 100, 320, 330, 500, 900, 0)
QUIESCENCE_DEPTH = 4


def _piece_bonus(kind: int, rank: int, center: int) -> int:
    if kind == PAWN:
        return 4 * rank + rank * rank + 2 * center
    if kind == KNIGHT:
        return 7 * center
    if kind == BISHOP:
        return 4 * center
    if kind == ROOK:
        return 12 if rank == 6 else 0
    if kind == QUEEN:
        return 2 * center
    return 0


def evaluate(position: Position) -> int:
    """Material and piece placement in centipawns from the side to move."""
    score = 0
    white_material, black_material, nonpawn_material = 0, 0, 0
    white_king, black_king = 0, 0
    for square, piece in enumerate(position.board):
        if not piece:
            continue
        rank = square // 8
        center = _centrality(square)
        kind = abs(piece)
        if kind == KING:
            if piece > 0:
                white_king = square
            else:
                black_king = square
            continue
        value = VALUES[kind]
        if kind != PAWN:
            nonpawn_material += value
        if piece > 0:
            white_material += value
            score += value + _piece_bonus(kind, rank, center)
        else:
            black_material += value
            score -= value + _piece_bonus(kind, 7 - rank, center)
    endgame = nonpawn_material <= 2600
    score += _king_bonus(white_king, WHITE, endgame) - _king_bonus(black_king, -WHITE, endgame)
    if min(white_material, black_material) == 0 and max(white_material, black_material) >= 500:
        winning_side = WHITE if white_material > black_material else -WHITE
        weak_king = black_king if winning_side == WHITE else white_king
        distance = abs(white_king % 8 - black_king % 8) + abs(white_king // 8 - black_king // 8)
        score += winning_side * (22 * (6 - _centrality(weak_king)) + 12 * (14 - distance))
    return score * position.turn


def _centrality(square: int) -> int:
    file, rank = square % 8, square // 8
    return min(file, 7 - file) + min(rank, 7 - rank)


def _king_bonus(square: int, side: int, endgame: bool) -> int:
    center = _centrality(square)
    if endgame:
        return 10 * center
    home_rank = 0 if side == WHITE else 7
    return 20 if square // 8 == home_rank and center <= 2 else -3 * center


def _capture(position: Position, move: Move) -> int:
    victim = abs(position.board[move.target])
    if move.target == position.ep and abs(position.board[move.source]) == PAWN:
        return PAWN
    return victim


def _order(
    position: Position,
    children: Iterable[tuple[Move, Position]],
    preferred: Move | None = None,
) -> list[tuple[Move, Position]]:
    def priority(item: tuple[Move, Position]) -> int:
        move = item[0]
        if move == preferred:
            return MATE
        victim = _capture(position, move)
        capture_score = (
            10 * VALUES[victim] - VALUES[abs(position.board[move.source])] if victim else 0
        )
        return capture_score + 10 * VALUES[move.promotion]

    return sorted(children, key=priority, reverse=True)


@dataclass(frozen=True, slots=True)
class SearchResult:
    move: Move | None
    score: int
    depth: int
    nodes: int
    pv: tuple[Move, ...] = ()


class _SearchStopped(Exception):
    pass


class _Search:
    def __init__(
        self,
        game: Game,
        seconds: float | None,
        nodes: int | None,
        stopped: Callable[[], bool] | None,
    ) -> None:
        self.history = game.repetitions.copy()
        self.deadline = monotonic() + seconds if seconds is not None else None
        self.node_limit = nodes
        self.stopped = stopped
        self.nodes = 0
        self.pv: dict[int, tuple[Move, ...]] = {}

    def visit(self) -> None:
        if (
            self.stopped is not None
            and self.stopped()
            or self.deadline is not None
            and monotonic() >= self.deadline
            or self.node_limit is not None
            and self.nodes >= self.node_limit
        ):
            raise _SearchStopped
        self.nodes += 1

    def child_score(self, position: Position, depth: int, alpha: int, beta: int, ply: int) -> int:
        key = position.repetition_key()
        self.history[key] += 1
        try:
            return -self.negamax(position, depth, -beta, -alpha, ply)
        finally:
            self.history[key] -= 1
            if self.history[key] == 0:
                del self.history[key]

    def negamax(self, position: Position, depth: int, alpha: int, beta: int, ply: int) -> int:
        self.visit()
        self.pv[ply] = ()
        children = position.legal_children()
        first = next(children, None)
        result = outcome(position, first is not None, self.history[position.repetition_key()])
        if result is not None:
            return -MATE + ply if result.winner else 0
        children = chain((first,), children)
        if depth <= 0:
            static = evaluate(position)
            if depth == -QUIESCENCE_DEPTH:
                return static
            if not position.in_check():
                if static >= beta:
                    return static
                alpha = max(alpha, static)
                children = (
                    item for item in children if item[0].promotion or _capture(position, item[0])
                )
        for move, child in _order(position, children):
            score = self.child_score(child, depth - 1, alpha, beta, ply + 1)
            if score > alpha:
                self.pv[ply] = (move, *self.pv[ply + 1])
            if score >= beta:
                return score
            alpha = max(alpha, score)
        return alpha


def search(
    game: Game,
    depth: int = 3,
    *,
    seconds: float | None = None,
    nodes: int | None = None,
    stopped: Callable[[], bool] | None = None,
    root_moves: set[str] | None = None,
    root_order: dict[Move, float] | None = None,
    on_depth: Callable[[SearchResult], None] | None = None,
) -> SearchResult:
    """Return the best move from the last completed iteration."""
    if depth < 1:
        raise ValueError("search depth must be positive")
    position = game.position
    children = list(position.legal_children())
    terminal = outcome(position, bool(children), game.repetitions[position.repetition_key()])
    if terminal is not None:
        return SearchResult(None, -MATE if terminal.winner else 0, 0, 0)
    if root_moves is not None:
        children = [(move, child) for move, child in children if move.uci() in root_moves]
        if not children:
            return SearchResult(None, 0, 0, 0)
    if root_order is not None:
        children.sort(key=lambda item: root_order.get(item[0], 0), reverse=True)
    runner = _Search(game, seconds, nodes, stopped)
    first = _order(position, children)[0][0]
    best = SearchResult(first, evaluate(position), 0, 0, (first,))
    for iteration in range(1, depth + 1):
        score = -MATE
        move = best.move
        variation = best.pv
        try:
            for candidate, child in _order(position, children, move):
                value = runner.child_score(child, iteration - 1, score, MATE, 1)
                if value > score:
                    move, score = candidate, value
                    variation = (candidate, *runner.pv[1])
        except _SearchStopped:
            break
        best = SearchResult(move, score, iteration, runner.nodes, variation)
        if on_depth is not None:
            on_depth(best)
        if abs(score) >= MATE_THRESHOLD:
            break
    return SearchResult(best.move, best.score, best.depth, runner.nodes, best.pv)
