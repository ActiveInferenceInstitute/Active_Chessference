"""Generic W x H chess rules engine for minichess variants (SPEC family M1).

The default variant is Gardner's minichess (5 x 5): the standard chess start
position without the three king-side pieces, played under classical chess rules
except that pawns never move two squares, there is no en passant and no
castling (Mhalla and Prost, "Gardner's Minichess Variant is solved",
arXiv:1307.7118, 2013, §1). Promotion follows classical chess: queen, rook,
bishop or knight on the last rank. Stalemate is a draw.

The engine is pure (``push`` returns a new position) and returns legal moves in
canonical sorted-UCI order. Square ``a1 = 0`` and index ``rank * width + file``;
square contents use the same 13-value code as the standard oracle (``0`` empty,
``1..6`` white P N B R Q K, ``7..12`` black). Configured as 8 x 8 with double
pawn pushes it reproduces the standard oracle's legal moves on every position
without castling rights or an en passant square (``tests/test_minichess.py``).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from functools import cache
from typing import NamedTuple

from gnn_chess.oracle.board import (
    BISHOP,
    BLACK,
    CODE_SYMBOLS,
    EMPTY,
    KING,
    KNIGHT,
    PAWN,
    PIECE_LETTERS,
    PIECE_VALUES,
    QUEEN,
    ROOK,
    WHITE,
    color_of,
    kind_of,
    piece_code,
)

FILES = "abcdefghij"


@dataclass(frozen=True)
class Variant:
    """Board geometry and the rule switches that differ between variants."""

    name: str
    width: int
    height: int
    start_fen: str
    promotions: tuple[int, ...] = (QUEEN, ROOK, BISHOP, KNIGHT)
    double_push: bool = False

    def __post_init__(self) -> None:
        if not 3 <= self.width <= len(FILES) or not 3 <= self.height <= 9:
            raise ValueError("board must be 3..10 files and 3..9 ranks")
        if not self.promotions or any(
            p not in (KNIGHT, BISHOP, ROOK, QUEEN) for p in self.promotions
        ):
            raise ValueError("promotions must be a non-empty subset of N, B, R, Q")

    @property
    def squares(self) -> int:
        return self.width * self.height


GARDNER = Variant("gardner_5x5", 5, 5, "rnbqk/ppppp/5/PPPPP/RNBQK w - - 0 1")
STANDARD_8X8 = Variant(
    "standard_8x8_no_castling",
    8,
    8,
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
    double_push=True,
)


class MiniMove(NamedTuple):
    from_square: int
    to_square: int
    promotion: int = 0


@dataclass(frozen=True, slots=True)
class MiniPosition:
    variant: Variant
    board: tuple[int, ...]
    turn: int = WHITE
    halfmove_clock: int = 0
    fullmove_number: int = 1

    def __post_init__(self) -> None:
        if len(self.board) != self.variant.squares:
            raise ValueError(f"{self.variant.name} positions have {self.variant.squares} squares")

    def king_square(self, color: int) -> int:
        try:
            return self.board.index(piece_code(color, KING))
        except ValueError:
            return -1


# ----------------------------------------------------------------- geometry


@dataclass(frozen=True)
class Geometry:
    knight: tuple[tuple[int, ...], ...]
    king: tuple[tuple[int, ...], ...]
    rook_rays: tuple[tuple[tuple[int, ...], ...], ...]
    bishop_rays: tuple[tuple[tuple[int, ...], ...], ...]
    pawn_attacks: tuple[tuple[tuple[int, ...], ...], ...]  # [color][square]
    pawn_attackers: tuple[tuple[tuple[int, ...], ...], ...]  # [color][square]


@cache
def geometry(width: int, height: int) -> Geometry:
    def inside(f: int, r: int) -> bool:
        return 0 <= f < width and 0 <= r < height

    def leaper(offsets: tuple[tuple[int, int], ...]) -> tuple[tuple[int, ...], ...]:
        table = []
        for sq in range(width * height):
            f, r = sq % width, sq // width
            table.append(
                tuple((r + dr) * width + f + df for df, dr in offsets if inside(f + df, r + dr))
            )
        return tuple(table)

    def rays(dirs: tuple[tuple[int, int], ...]) -> tuple[tuple[tuple[int, ...], ...], ...]:
        table = []
        for sq in range(width * height):
            f, r = sq % width, sq // width
            per = []
            for df, dr in dirs:
                ray = []
                ff, rr = f + df, r + dr
                while inside(ff, rr):
                    ray.append(rr * width + ff)
                    ff, rr = ff + df, rr + dr
                per.append(tuple(ray))
            table.append(tuple(per))
        return tuple(table)

    return Geometry(
        knight=leaper(((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))),
        king=leaper(((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))),
        rook_rays=rays(((1, 0), (-1, 0), (0, 1), (0, -1))),
        bishop_rays=rays(((1, 1), (1, -1), (-1, 1), (-1, -1))),
        pawn_attacks=(leaper(((-1, 1), (1, 1))), leaper(((-1, -1), (1, -1)))),
        pawn_attackers=(leaper(((-1, -1), (1, -1))), leaper(((-1, 1), (1, 1)))),
    )


def square_name(variant: Variant, square: int) -> str:
    return FILES[square % variant.width] + str(square // variant.width + 1)


def parse_square(variant: Variant, name: str) -> int:
    if len(name) != 2 or name[0] not in FILES[: variant.width]:
        raise ValueError(f"invalid square {name!r} for {variant.name}")
    rank = int(name[1]) - 1
    if not 0 <= rank < variant.height:
        raise ValueError(f"invalid square {name!r} for {variant.name}")
    return rank * variant.width + FILES.index(name[0])


def uci(variant: Variant, move: MiniMove) -> str:
    suffix = PIECE_LETTERS[move.promotion].lower() if move.promotion else ""
    return square_name(variant, move.from_square) + square_name(variant, move.to_square) + suffix


def move_from_uci(variant: Variant, text: str) -> MiniMove:
    if len(text) not in (4, 5):
        raise ValueError(f"invalid UCI move {text!r}")
    promotion = PIECE_LETTERS.index(text[4].upper()) if len(text) == 5 else 0
    return MiniMove(parse_square(variant, text[:2]), parse_square(variant, text[2:4]), promotion)


# ---------------------------------------------------------------------- FEN


def from_fen(fen: str, variant: Variant = GARDNER) -> MiniPosition:
    fields = fen.split()
    if len(fields) == 4:
        fields += ["0", "1"]
    if len(fields) != 6:
        raise ValueError(f"FEN needs 6 fields: {fen!r}")
    placement, side, castling, ep, half, full = fields
    if castling != "-" or ep != "-":
        raise ValueError(f"{variant.name} has no castling or en passant: {fen!r}")
    rows = placement.split("/")
    if len(rows) != variant.height:
        raise ValueError(f"{variant.name} FEN needs {variant.height} ranks")
    board = [EMPTY] * variant.squares
    for index, row in enumerate(rows):
        rank = variant.height - 1 - index
        file = 0
        for char in row:
            if char.isdigit():
                file += int(char)
                continue
            if char not in CODE_SYMBOLS[1:] or file >= variant.width:
                raise ValueError(f"bad FEN rank {row!r}")
            board[rank * variant.width + file] = CODE_SYMBOLS.index(char)
            file += 1
        if file != variant.width:
            raise ValueError(f"FEN rank {row!r} has {file} files, expected {variant.width}")
    if side not in ("w", "b"):
        raise ValueError(f"invalid side {side!r}")
    return MiniPosition(
        variant, tuple(board), WHITE if side == "w" else BLACK, int(half), int(full)
    )


def to_fen(position: MiniPosition) -> str:
    v = position.variant
    rows = []
    for rank in range(v.height - 1, -1, -1):
        row, empty = "", 0
        for file in range(v.width):
            code = position.board[rank * v.width + file]
            if code:
                row += (str(empty) if empty else "") + CODE_SYMBOLS[code]
                empty = 0
            else:
                empty += 1
        rows.append(row + (str(empty) if empty else ""))
    side = "w" if position.turn == WHITE else "b"
    return f"{'/'.join(rows)} {side} - - {position.halfmove_clock} {position.fullmove_number}"


def start(variant: Variant = GARDNER) -> MiniPosition:
    return from_fen(variant.start_fen, variant)


# ----------------------------------------------------------- move generation


def is_attacked(variant: Variant, board: tuple[int, ...] | list[int], square: int, by: int) -> bool:
    g = geometry(variant.width, variant.height)
    offset = 6 * by
    if any(board[o] == PAWN + offset for o in g.pawn_attackers[by][square]):
        return True
    if any(board[o] == KNIGHT + offset for o in g.knight[square]):
        return True
    if any(board[o] == KING + offset for o in g.king[square]):
        return True
    for rays, kinds in ((g.rook_rays, (ROOK, QUEEN)), (g.bishop_rays, (BISHOP, QUEEN))):
        for ray in rays[square]:
            for o in ray:
                code = board[o]
                if code:
                    if code - offset in kinds and color_of(code) == by:
                        return True
                    break
    return False


def in_check(position: MiniPosition, color: int | None = None) -> bool:
    side = position.turn if color is None else color
    king = position.king_square(side)
    return king >= 0 and is_attacked(position.variant, position.board, king, 1 - side)


def pseudo_legal_moves(position: MiniPosition) -> list[MiniMove]:
    v = position.variant
    g = geometry(v.width, v.height)
    board = position.board
    color = position.turn
    offset = 6 * color
    lo, hi = (7, 12) if color == WHITE else (1, 6)
    forward = v.width if color == WHITE else -v.width
    last_rank = v.height - 1 if color == WHITE else 0
    start_rank = 1 if color == WHITE else v.height - 2
    moves: list[MiniMove] = []
    for sq, code in enumerate(board):
        if not code or color_of(code) != color:
            continue
        kind = code - offset
        if kind == PAWN:
            target = sq + forward
            if 0 <= target < v.squares and not board[target]:
                if target // v.width == last_rank:
                    moves.extend(MiniMove(sq, target, p) for p in v.promotions)
                else:
                    moves.append(MiniMove(sq, target))
                    double = target + forward
                    if v.double_push and sq // v.width == start_rank and not board[double]:
                        moves.append(MiniMove(sq, double))
            for target in g.pawn_attacks[color][sq]:
                victim = board[target]
                if victim and lo <= victim <= hi:
                    if target // v.width == last_rank:
                        moves.extend(MiniMove(sq, target, p) for p in v.promotions)
                    else:
                        moves.append(MiniMove(sq, target))
        elif kind in (KNIGHT, KING):
            table = g.knight if kind == KNIGHT else g.king
            moves.extend(MiniMove(sq, t) for t in table[sq] if not board[t] or lo <= board[t] <= hi)
        else:
            ray_sets = []
            if kind in (ROOK, QUEEN):
                ray_sets.append(g.rook_rays[sq])
            if kind in (BISHOP, QUEEN):
                ray_sets.append(g.bishop_rays[sq])
            for rays in ray_sets:
                for ray in rays:
                    for t in ray:
                        victim = board[t]
                        if not victim:
                            moves.append(MiniMove(sq, t))
                        else:
                            if lo <= victim <= hi:
                                moves.append(MiniMove(sq, t))
                            break
    return moves


def _apply(position: MiniPosition, move: MiniMove) -> list[int]:
    board = list(position.board)
    code = board[move.from_square]
    board[move.from_square] = EMPTY
    board[move.to_square] = piece_code(position.turn, move.promotion) if move.promotion else code
    return board


def _safe(position: MiniPosition, move: MiniMove) -> bool:
    board = _apply(position, move)
    king_code = piece_code(position.turn, KING)
    king = (
        move.to_square
        if position.board[move.from_square] == king_code
        else (board.index(king_code) if king_code in board else -1)
    )
    return king < 0 or not is_attacked(position.variant, board, king, 1 - position.turn)


def legal_moves(position: MiniPosition) -> list[MiniMove]:
    v = position.variant
    moves = [m for m in pseudo_legal_moves(position) if _safe(position, m)]
    moves.sort(key=lambda m: uci(v, m))
    return moves


def has_legal_move(position: MiniPosition) -> bool:
    return any(_safe(position, m) for m in pseudo_legal_moves(position))


def push(position: MiniPosition, move: MiniMove) -> MiniPosition:
    """Apply a pseudo-legal move (use :class:`MiniGame` for checked play)."""
    board = _apply(position, move)
    moved = position.board[move.from_square]
    capture = bool(position.board[move.to_square])
    halfmove = 0 if kind_of(moved) == PAWN or capture else position.halfmove_clock + 1
    fullmove = position.fullmove_number + (1 if position.turn == BLACK else 0)
    return MiniPosition(position.variant, tuple(board), 1 - position.turn, halfmove, fullmove)


def is_capture(position: MiniPosition, move: MiniMove) -> bool:
    return bool(position.board[move.to_square])


def perft(position: MiniPosition, depth: int) -> int:
    if depth == 0:
        return 1
    moves = legal_moves(position)
    if depth == 1:
        return len(moves)
    return sum(perft(push(position, m), depth - 1) for m in moves)


def transposition_key(position: MiniPosition) -> tuple[tuple[int, ...], int]:
    return (position.board, position.turn)


# ------------------------------------------------------------------ outcomes

CHECKMATE = "checkmate"
STALEMATE = "stalemate"
INSUFFICIENT_MATERIAL = "insufficient_material"
FIFTY_MOVES = "fifty_moves"
THREEFOLD_REPETITION = "threefold_repetition"


class MiniOutcome(NamedTuple):
    termination: str
    winner: int | None

    def result(self) -> str:
        if self.winner is None:
            return "1/2-1/2"
        return "1-0" if self.winner == WHITE else "0-1"


def _side_insufficient(position: MiniPosition, color: int) -> bool:
    """Whether ``color`` cannot mate (python-chess semantics, as the standard oracle)."""
    v = position.variant
    own = [kind_of(c) for c in position.board if c and color_of(c) == color]
    other = [kind_of(c) for c in position.board if c and color_of(c) != color]
    if any(k in (PAWN, ROOK, QUEEN) for k in own):
        return False
    if KNIGHT in own:
        return len(own) <= 2 and all(k in (KING, QUEEN) for k in other)
    if BISHOP in own:
        colours = {
            (sq % v.width + sq // v.width) % 2
            for sq, c in enumerate(position.board)
            if c and kind_of(c) == BISHOP
        }
        return len(colours) == 1 and PAWN not in other and KNIGHT not in other
    return True


def is_insufficient_material(position: MiniPosition) -> bool:
    """Both sides lack mating material (same conventions as the standard oracle)."""
    return _side_insufficient(position, WHITE) and _side_insufficient(position, BLACK)


def position_outcome(position: MiniPosition) -> MiniOutcome | None:
    if not has_legal_move(position):
        if in_check(position):
            return MiniOutcome(CHECKMATE, 1 - position.turn)
        return MiniOutcome(STALEMATE, None)
    if is_insufficient_material(position):
        return MiniOutcome(INSUFFICIENT_MATERIAL, None)
    return None


@dataclass(slots=True)
class MiniGame:
    """A minichess game; draws by the fifty-move rule and threefold repetition
    are adjudicated automatically (the ``oracle_adjudicated`` history policy)."""

    positions: list[MiniPosition] = field(default_factory=lambda: [start()])
    moves: list[MiniMove] = field(default_factory=list)
    _keys: Counter[tuple[tuple[int, ...], int]] = field(default_factory=Counter)

    def __post_init__(self) -> None:
        if not self._keys:
            for position in self.positions:
                self._keys[transposition_key(position)] += 1

    @property
    def position(self) -> MiniPosition:
        return self.positions[-1]

    @property
    def turn(self) -> int:
        return self.position.turn

    def legal_moves(self) -> list[MiniMove]:
        return legal_moves(self.position)

    def push(self, move: MiniMove) -> MiniPosition:
        if move not in legal_moves(self.position):
            raise ValueError(f"illegal move {uci(self.position.variant, move)}")
        nxt = push(self.position, move)
        self.positions.append(nxt)
        self.moves.append(move)
        self._keys[transposition_key(nxt)] += 1
        return nxt

    def repetitions(self) -> int:
        return self._keys[transposition_key(self.position)]

    def outcome(self) -> MiniOutcome | None:
        result = position_outcome(self.position)
        if result is not None:
            return result
        if self.position.halfmove_clock >= 100:
            return MiniOutcome(FIFTY_MOVES, None)
        if self.repetitions() >= 3:
            return MiniOutcome(THREEFOLD_REPETITION, None)
        return None

    def ply(self) -> int:
        return len(self.moves)


# ------------------------------------------------------------------ features

FEATURE_NAMES: tuple[str, ...] = ("material", "piece_square", "mobility", "threats", "mop_up")


def _center_distance(variant: Variant, square: int) -> float:
    f, r = square % variant.width, square // variant.width
    cf, cr = (variant.width - 1) / 2, (variant.height - 1) / 2
    return max(abs(f - cf), abs(r - cr))


def _pseudo_count(position: MiniPosition, color: int) -> int:
    probe = (
        position
        if position.turn == color
        else MiniPosition(position.variant, position.board, color, 0, 1)
    )
    return sum(
        1 for m in pseudo_legal_moves(probe) if kind_of(position.board[m.from_square]) != KING
    )


def _hanging(position: MiniPosition, color: int) -> float:
    v = position.variant
    worst = 0.0
    for sq, code in enumerate(position.board):
        if not code or color_of(code) != color or kind_of(code) == KING:
            continue
        if is_attacked(v, position.board, sq, 1 - color) and not is_attacked(
            v, position.board, sq, color
        ):
            worst = max(worst, PIECE_VALUES[kind_of(code)])
    return worst


def features(position: MiniPosition) -> tuple[float, ...]:
    """White-minus-Black features in pawn units; antisymmetric under colour flip."""
    v = position.variant
    material = pst = 0.0
    for sq, code in enumerate(position.board):
        if not code:
            continue
        kind = kind_of(code)
        sign = 1.0 if color_of(code) == WHITE else -1.0
        material += sign * PIECE_VALUES[kind]
        rank = sq // v.width
        if kind == PAWN:
            advance = rank - 1 if color_of(code) == WHITE else v.height - 2 - rank
            pst += sign * 0.1 * advance
        elif kind in (KNIGHT, BISHOP, QUEEN):
            pst += sign * 0.1 * (1.5 - _center_distance(v, sq))
    mobility = 0.1 * (_pseudo_count(position, WHITE) - _pseudo_count(position, BLACK))
    hang_w, hang_b = _hanging(position, WHITE), _hanging(position, BLACK)
    threats = 0.9 * hang_b - 0.3 * hang_w if position.turn == WHITE else 0.3 * hang_b - 0.9 * hang_w
    mop_up = 0.0
    if abs(material) >= 3.0:
        winner = WHITE if material > 0 else BLACK
        strong, weak = position.king_square(winner), position.king_square(1 - winner)
        if strong >= 0 and weak >= 0:
            distance = abs(strong % v.width - weak % v.width) + abs(
                strong // v.width - weak // v.width
            )
            value = 0.15 * _center_distance(v, weak) + 0.05 * (v.width + v.height - 2 - distance)
            mop_up = value if winner == WHITE else -value
    return (material, pst, mobility, threats, mop_up)


def flip(position: MiniPosition) -> MiniPosition:
    """Colour flip: mirror ranks, swap colours and the side to move."""
    v = position.variant
    board = [0] * v.squares
    for sq, code in enumerate(position.board):
        if code:
            f, r = sq % v.width, sq // v.width
            board[(v.height - 1 - r) * v.width + f] = code + 6 if code <= 6 else code - 6
    return MiniPosition(
        v, tuple(board), 1 - position.turn, position.halfmove_clock, position.fullmove_number
    )
