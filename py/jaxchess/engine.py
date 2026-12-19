"""Positions, legal moves, and game results for standard chess."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field

WHITE, BLACK = 1, -1
EMPTY, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = range(7)
PIECES = ".PNBRQK"
FILES, RANKS = "abcdefgh", "12345678"
PROMOTIONS = (QUEEN, ROOK, BISHOP, KNIGHT)
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def square_name(square: int) -> str:
    return FILES[square % 8] + RANKS[square // 8]


def parse_square(name: str) -> int:
    if len(name) != 2 or name[0] not in FILES or name[1] not in RANKS:
        raise ValueError(f"invalid square {name!r}")
    return 8 * RANKS.index(name[1]) + FILES.index(name[0])


@dataclass(frozen=True, slots=True)
class Move:
    source: int
    target: int
    promotion: int = EMPTY

    def uci(self) -> str:
        suffix = PIECES[self.promotion].lower() if self.promotion else ""
        return square_name(self.source) + square_name(self.target) + suffix


def _ray(square: int, dx: int, dy: int) -> Iterator[int]:
    x, y = square % 8 + dx, square // 8 + dy
    while 0 <= x < 8 and 0 <= y < 8:
        yield y * 8 + x
        x, y = x + dx, y + dy


ORTHOGONAL = ((1, 0), (-1, 0), (0, 1), (0, -1))
DIAGONAL = ((1, 1), (1, -1), (-1, 1), (-1, -1))
KNIGHT_OFFSETS = ((1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1))


def _targets(offsets: tuple[tuple[int, int], ...]) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(target for dx, dy in offsets if (target := next(_ray(sq, dx, dy), None)) is not None)
        for sq in range(64)
    )


KING_TARGETS = _targets(ORTHOGONAL + DIAGONAL)
KNIGHT_TARGETS = _targets(KNIGHT_OFFSETS)
PAWN_TARGETS = {side: _targets(((1, side), (-1, side))) for side in (WHITE, BLACK)}
RAYS = tuple(
    tuple(tuple(_ray(sq, *offset)) for offset in ORTHOGONAL + DIAGONAL) for sq in range(64)
)
RIGHTS = "KQkq"
CASTLING_MASK = {0: 2, 4: 3, 7: 1, 56: 8, 60: 12, 63: 4}


def _symbol(piece: int) -> str:
    return PIECES[piece] if piece >= 0 else PIECES[-piece].lower()


@dataclass(frozen=True, slots=True)
class Position:
    """Squares run from a1=0 to h8=63. Negative pieces belong to Black."""

    board: tuple[int, ...]
    turn: int
    castling: int
    ep: int | None
    halfmove: int
    fullmove: int

    @classmethod
    def from_fen(cls, fen: str = START_FEN) -> "Position":
        fields = fen.split()
        if len(fields) != 6:
            raise ValueError("FEN requires six fields")
        layout, active, rights, target, halfmove, fullmove = fields
        rows = layout.split("/")
        if len(rows) != 8:
            raise ValueError("FEN requires eight ranks")
        board = []
        for row in reversed(rows):
            rank = []
            for token in row:
                if token in RANKS:
                    rank.extend([EMPTY] * int(token))
                elif token.upper() in PIECES[1:]:
                    piece = PIECES.index(token.upper())
                    rank.append(piece if token.isupper() else -piece)
                else:
                    raise ValueError(f"invalid FEN piece {token!r}")
            if len(rank) != 8:
                raise ValueError("each FEN rank must describe eight squares")
            board.extend(rank)
        if board.count(KING) != 1 or board.count(-KING) != 1:
            raise ValueError("FEN requires one king per side")
        if active not in ("w", "b"):
            raise ValueError("FEN side to move must be w or b")
        if rights != "-" and (set(rights) - set(RIGHTS) or len(set(rights)) != len(rights)):
            raise ValueError("invalid FEN castling rights")
        turn = WHITE if active == "w" else BLACK
        ep = None if target == "-" else parse_square(target)
        if ep is not None and (ep // 8 != (5 if turn == WHITE else 2) or board[ep]):
            raise ValueError("invalid FEN en passant target")
        if not (
            halfmove.isascii()
            and halfmove.isdecimal()
            and fullmove.isascii()
            and fullmove.isdecimal()
        ):
            raise ValueError("FEN move counters must be non-negative integers")
        if int(fullmove) < 1:
            raise ValueError("FEN fullmove number must be positive")
        castling = sum(1 << index for index, right in enumerate(RIGHTS) if right in rights)
        return cls(tuple(board), turn, castling, ep, int(halfmove), int(fullmove))

    def fen(self) -> str:
        rows = []
        for start in range(56, -1, -8):
            row = ""
            empty = 0
            for piece in self.board[start : start + 8]:
                if piece == EMPTY:
                    empty += 1
                else:
                    if empty:
                        row += str(empty)
                        empty = 0
                    row += _symbol(piece)
            if empty:
                row += str(empty)
            rows.append(row)
        rights = "".join(
            right for index, right in enumerate(RIGHTS) if self.castling & (1 << index)
        )
        active = "w" if self.turn == WHITE else "b"
        target = "-" if self.ep is None else square_name(self.ep)
        return f"{'/'.join(rows)} {active} {rights or '-'} {target} {self.halfmove} {self.fullmove}"

    def diagram(self) -> str:
        rows = []
        for rank in range(7, -1, -1):
            pieces = " ".join(_symbol(piece) for piece in self.board[8 * rank : 8 * rank + 8])
            rows.append(f"{rank + 1}  {pieces}")
        return "\n".join([*rows, "   a b c d e f g h"])

    def attacked(self, square: int, by: int) -> bool:
        board = self.board
        if any(board[src] == by * PAWN for src in PAWN_TARGETS[-by][square]):
            return True
        if any(board[src] == by * KNIGHT for src in KNIGHT_TARGETS[square]):
            return True
        if any(board[src] == by * KING for src in KING_TARGETS[square]):
            return True
        for index, ray in enumerate(RAYS[square]):
            slider = ROOK if index < 4 else BISHOP
            for src in ray:
                piece = board[src]
                if piece:
                    if piece == by * slider or piece == by * QUEEN:
                        return True
                    break
        return False

    def in_check(self, side: int | None = None) -> bool:
        side = self.turn if side is None else side
        return self.attacked(self.board.index(side * KING), -side)

    def _castle_moves(self, source: int) -> Iterator[Move]:
        side = self.turn
        home = 4 if side == WHITE else 60
        rights = self.castling >> (0 if side == WHITE else 2)
        if source != home or not rights & 3 or self.attacked(home, -side):
            return
        if (
            rights & 1
            and self.board[home + 3] == side * ROOK
            and not any(self.board[home + 1 : home + 3])
            and not self.attacked(home + 1, -side)
        ):
            yield Move(home, home + 2)
        if (
            rights & 2
            and self.board[home - 4] == side * ROOK
            and not any(self.board[home - 3 : home])
            and not self.attacked(home - 1, -side)
        ):
            yield Move(home, home - 2)

    def _en_passant(self, target: int) -> bool:
        return target == self.ep and self.board[target - 8 * self.turn] == -self.turn * PAWN

    def _pseudo_legal_moves(self) -> Iterator[Move]:
        board, side = self.board, self.turn
        for source, piece in enumerate(board):
            if piece * side <= 0:
                continue
            kind = abs(piece)
            if kind == PAWN:
                forward = source + 8 * side
                if 0 <= forward < 64 and not board[forward]:
                    yield from _pawn_moves(source, forward)
                    if source // 8 == (1 if side == WHITE else 6) and not board[forward + 8 * side]:
                        yield Move(source, forward + 8 * side)
                for target in PAWN_TARGETS[side][source]:
                    capture = board[target]
                    if (capture * side < 0 and abs(capture) != KING) or self._en_passant(target):
                        yield from _pawn_moves(source, target)
            elif kind in (KNIGHT, KING):
                targets = KNIGHT_TARGETS if kind == KNIGHT else KING_TARGETS
                for target in targets[source]:
                    if board[target] * side <= 0 and abs(board[target]) != KING:
                        yield Move(source, target)
                if kind == KING:
                    yield from self._castle_moves(source)
            else:
                rays = RAYS[source]
                if kind == BISHOP:
                    rays = rays[4:]
                elif kind == ROOK:
                    rays = rays[:4]
                for ray in rays:
                    for target in ray:
                        capture = board[target]
                        if capture * side <= 0 and abs(capture) != KING:
                            yield Move(source, target)
                        if capture:
                            break

    def after(self, move: Move) -> "Position":
        """Apply an already validated move."""
        source, target = move.source, move.target
        board = list(self.board)
        piece, captured, side = board[source], board[target], self.turn
        board[source] = EMPTY
        board[target] = move.promotion * side if move.promotion else piece
        ep = None
        if abs(piece) == PAWN:
            if target == self.ep:
                board[target - 8 * side] = EMPTY
            if abs(target - source) == 16:
                ep = (source + target) // 2
        if abs(piece) == KING and abs(target - source) == 2:
            rook_from, rook_to = (
                (source + 3, source + 1) if target > source else (source - 4, source - 1)
            )
            board[rook_to], board[rook_from] = board[rook_from], EMPTY
        castling = self.castling & ~(CASTLING_MASK.get(source, 0) | CASTLING_MASK.get(target, 0))
        halfmove = 0 if abs(piece) == PAWN or captured else self.halfmove + 1
        return Position(
            tuple(board), -side, castling, ep, halfmove, self.fullmove + (side == BLACK)
        )

    def legal_children(self) -> Iterator[tuple[Move, "Position"]]:
        for move in self._pseudo_legal_moves():
            child = self.after(move)
            if not child.in_check(self.turn):
                yield move, child

    def legal_moves(self) -> tuple[Move, ...]:
        return tuple(move for move, _ in self.legal_children())

    def parse_move(self, uci: str) -> Move:
        for move, _ in self.legal_children():
            if move.uci() == uci:
                return move
        raise ValueError(f"illegal move {uci!r}")

    def repetition_key(self) -> tuple[tuple[int, ...], int, int, int | None]:
        ep = None
        if self.ep is not None:
            for source in PAWN_TARGETS[-self.turn][self.ep]:
                if (
                    self.board[source] == self.turn * PAWN
                    and self._en_passant(self.ep)
                    and not self.after(Move(source, self.ep)).in_check(self.turn)
                ):
                    ep = self.ep
                    break
        return self.board, self.turn, self.castling, ep

    def insufficient_material(self) -> bool:
        minors = []
        for square, piece in enumerate(self.board):
            kind = abs(piece)
            if kind in (PAWN, ROOK, QUEEN):
                return False
            if kind in (KNIGHT, BISHOP):
                minors.append((square, kind))
        if len(minors) <= 1:
            return True
        return (
            all(kind == BISHOP for _, kind in minors)
            and len({(square % 8 + square // 8) % 2 for square, _ in minors}) == 1
        )


def _pawn_moves(source: int, target: int) -> Iterator[Move]:
    if target // 8 in (0, 7):
        for kind in PROMOTIONS:
            yield Move(source, target, kind)
    else:
        yield Move(source, target)


@dataclass(frozen=True, slots=True)
class Outcome:
    winner: int
    reason: str


def outcome(position: Position, has_moves: bool, repetitions: int) -> Outcome | None:
    """Automatically adjudicate draws at the threefold and fifty-move claim thresholds."""
    if not has_moves:
        if position.in_check():
            return Outcome(-position.turn, "checkmate")
        return Outcome(0, "stalemate")
    if repetitions >= 3:
        return Outcome(0, "threefold repetition")
    if position.halfmove >= 100:
        return Outcome(0, "fifty-move rule")
    if position.insufficient_material():
        return Outcome(0, "insufficient material")
    return None


@dataclass(slots=True)
class Game:
    position: Position = field(default_factory=Position.from_fen)
    repetitions: Counter = field(init=False)
    past: list = field(init=False)  # boards before the current one, oldest first
    start: str = field(init=False)  # FEN of the first position
    moves: list = field(init=False)  # UCI moves played since ``start``

    def __post_init__(self) -> None:
        self.repetitions = Counter([self.position.repetition_key()])
        self.past = []
        self.start = self.position.fen()
        self.moves = []

    def push(self, move: Move) -> None:
        """Record an already validated move and update the repetition and board history."""
        self.past.append(self.position.board)
        self.moves.append(move.uci())
        self.position = self.position.after(move)
        self.repetitions[self.position.repetition_key()] += 1

    def play(self, uci: str) -> None:
        self.push(self.position.parse_move(uci))

    def result(self) -> Outcome | None:
        return outcome(
            self.position,
            next(self.position.legal_children(), None) is not None,
            self.repetitions[self.position.repetition_key()],
        )


def perft(position: Position, depth: int) -> int:
    """Count move sequences, ignoring draw adjudication."""
    if depth < 0:
        raise ValueError("perft depth must be non-negative")
    if depth == 0:
        return 1
    if depth == 1:
        return sum(1 for _ in position.legal_children())
    return sum(perft(child, depth - 1) for _, child in position.legal_children())
