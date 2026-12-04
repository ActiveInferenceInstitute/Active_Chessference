"""Standard chess rules: positions, legal moves, move application and outcomes.

The rules oracle is the single source of truth for legality (GCH-ENC-001). It is
pure: :func:`push` returns a new :class:`Position` and never mutates its input.
Legal moves are returned in canonical sorted-UCI order.

Square indices run ``a1 = 0`` … ``h8 = 63`` (file = ``sq & 7``, rank = ``sq >> 3``).
Square contents use the 13-value code of the square-factor encoding: ``0`` is
empty, ``1..6`` are white pawn, knight, bishop, rook, queen, king, and ``7..12``
are the black pieces in the same order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

WHITE = 0
BLACK = 1

EMPTY = 0
PAWN = 1
KNIGHT = 2
BISHOP = 3
ROOK = 4
QUEEN = 5
KING = 6

CASTLE_WK = 1
CASTLE_WQ = 2
CASTLE_BK = 4
CASTLE_BQ = 8

FILES = "abcdefgh"
PIECE_LETTERS = " PNBRQK"
CODE_SYMBOLS = ".PNBRQKpnbrqk"
STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

PIECE_VALUES = (0.0, 1.0, 3.0, 3.25, 5.0, 9.0, 0.0)


def piece_code(color: int, kind: int) -> int:
    """Return the 13-value square code for a piece."""
    return kind + 6 * color


def kind_of(code: int) -> int:
    """Return the piece kind (1..6) of a nonzero square code, or 0 for empty."""
    return (code - 1) % 6 + 1 if code else EMPTY


def color_of(code: int) -> int:
    """Return the colour of a nonzero square code."""
    return WHITE if code <= 6 else BLACK


def square_name(square: int) -> str:
    return FILES[square & 7] + str((square >> 3) + 1)


def parse_square(name: str) -> int:
    if len(name) != 2 or name[0] not in FILES or name[1] not in "12345678":
        raise ValueError(f"invalid square name {name!r}")
    return FILES.index(name[0]) + 8 * (int(name[1]) - 1)


class Move(NamedTuple):
    """A move in from/to/promotion form; ``promotion`` is a piece kind or 0."""

    from_square: int
    to_square: int
    promotion: int = 0

    def uci(self) -> str:
        suffix = PIECE_LETTERS[self.promotion].lower() if self.promotion else ""
        return square_name(self.from_square) + square_name(self.to_square) + suffix

    @classmethod
    def from_uci(cls, text: str) -> Move:
        if len(text) not in (4, 5):
            raise ValueError(f"invalid UCI move {text!r}")
        promotion = 0
        if len(text) == 5:
            letter = text[4].upper()
            if letter not in "NBRQ":
                raise ValueError(f"invalid promotion in UCI move {text!r}")
            promotion = PIECE_LETTERS.index(letter)
        return cls(parse_square(text[:2]), parse_square(text[2:4]), promotion)

    def __str__(self) -> str:
        return self.uci()


def _on_board(file: int, rank: int) -> bool:
    return 0 <= file < 8 and 0 <= rank < 8


def _leaper_table(offsets: tuple[tuple[int, int], ...]) -> tuple[tuple[int, ...], ...]:
    table = []
    for square in range(64):
        file, rank = square & 7, square >> 3
        table.append(
            tuple(
                (rank + dr) * 8 + file + df for df, dr in offsets if _on_board(file + df, rank + dr)
            )
        )
    return tuple(table)


ROOK_DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))
BISHOP_DIRECTIONS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
KNIGHT_TARGETS = _leaper_table(
    ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))
)
KING_TARGETS = _leaper_table(((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)))


def _ray_table(
    directions: tuple[tuple[int, int], ...],
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    table = []
    for square in range(64):
        file, rank = square & 7, square >> 3
        rays = []
        for df, dr in directions:
            ray = []
            f, r = file + df, rank + dr
            while _on_board(f, r):
                ray.append(r * 8 + f)
                f, r = f + df, r + dr
            rays.append(tuple(ray))
        table.append(tuple(rays))
    return tuple(table)


ROOK_RAYS = _ray_table(ROOK_DIRECTIONS)
BISHOP_RAYS = _ray_table(BISHOP_DIRECTIONS)

# PAWN_ATTACKS[color][sq]: squares a pawn of `color` on `sq` attacks.
PAWN_ATTACKS = (
    _leaper_table(((-1, 1), (1, 1))),
    _leaper_table(((-1, -1), (1, -1))),
)
# PAWN_ATTACKERS[color][sq]: squares from which a pawn of `color` attacks `sq`.
PAWN_ATTACKERS = (
    _leaper_table(((-1, -1), (1, -1))),
    _leaper_table(((-1, 1), (1, 1))),
)

_CASTLING_CLEAR = {
    0: ~CASTLE_WQ,
    4: ~(CASTLE_WK | CASTLE_WQ),
    7: ~CASTLE_WK,
    56: ~CASTLE_BQ,
    60: ~(CASTLE_BK | CASTLE_BQ),
    63: ~CASTLE_BK,
}


@dataclass(frozen=True, slots=True)
class Position:
    """An immutable chess position (FEN fields, ``ep_square`` is -1 when absent)."""

    board: tuple[int, ...]
    turn: int = WHITE
    castling: int = 0
    ep_square: int = -1
    halfmove_clock: int = 0
    fullmove_number: int = 1

    def __post_init__(self) -> None:
        if len(self.board) != 64:
            raise ValueError("a position has exactly 64 squares")

    def king_square(self, color: int) -> int:
        try:
            return self.board.index(piece_code(color, KING))
        except ValueError:
            return -1

    def piece_at(self, square: int) -> int:
        return self.board[square]


def is_attacked(board: tuple[int, ...] | list[int], square: int, by_color: int) -> bool:
    """Return whether ``square`` is attacked by any piece of ``by_color``."""
    offset = 6 * by_color
    pawn = PAWN + offset
    for origin in PAWN_ATTACKERS[by_color][square]:
        if board[origin] == pawn:
            return True
    knight = KNIGHT + offset
    for origin in KNIGHT_TARGETS[square]:
        if board[origin] == knight:
            return True
    king = KING + offset
    for origin in KING_TARGETS[square]:
        if board[origin] == king:
            return True
    queen = QUEEN + offset
    rook = ROOK + offset
    for ray in ROOK_RAYS[square]:
        for origin in ray:
            code = board[origin]
            if code:
                if code in (rook, queen):
                    return True
                break
    bishop = BISHOP + offset
    for ray in BISHOP_RAYS[square]:
        for origin in ray:
            code = board[origin]
            if code:
                if code in (bishop, queen):
                    return True
                break
    return False


def attackers(board: tuple[int, ...], square: int, by_color: int) -> list[int]:
    """Return the squares of all pieces of ``by_color`` attacking ``square``."""
    found: list[int] = []
    offset = 6 * by_color
    found.extend(o for o in PAWN_ATTACKERS[by_color][square] if board[o] == PAWN + offset)
    found.extend(o for o in KNIGHT_TARGETS[square] if board[o] == KNIGHT + offset)
    found.extend(o for o in KING_TARGETS[square] if board[o] == KING + offset)
    for rays, kinds in ((ROOK_RAYS, (ROOK, QUEEN)), (BISHOP_RAYS, (BISHOP, QUEEN))):
        for ray in rays[square]:
            for origin in ray:
                code = board[origin]
                if code:
                    if code - offset in kinds and color_of(code) == by_color:
                        found.append(origin)
                    break
    return sorted(found)


def in_check(position: Position, color: int | None = None) -> bool:
    """Return whether ``color`` (default: side to move) is in check."""
    side = position.turn if color is None else color
    king = position.king_square(side)
    return king >= 0 and is_attacked(position.board, king, 1 - side)


def pseudo_legal_moves(position: Position) -> list[Move]:
    """Generate pseudo-legal moves (own king may be left in check)."""
    board = position.board
    color = position.turn
    offset = 6 * color
    enemy_low, enemy_high = (7, 12) if color == WHITE else (1, 6)
    moves: list[Move] = []
    forward = 8 if color == WHITE else -8
    start_rank = 1 if color == WHITE else 6
    promo_rank = 7 if color == WHITE else 0
    for square in range(64):
        code = board[square]
        if not code or color_of(code) != color:
            continue
        kind = code - offset
        if kind == PAWN:
            target = square + forward
            if 0 <= target < 64 and not board[target]:
                if target >> 3 == promo_rank:
                    moves.extend(Move(square, target, p) for p in (QUEEN, ROOK, BISHOP, KNIGHT))
                else:
                    moves.append(Move(square, target))
                    double = target + forward
                    if square >> 3 == start_rank and not board[double]:
                        moves.append(Move(square, double))
            for target in PAWN_ATTACKS[color][square]:
                victim = board[target]
                if (victim and enemy_low <= victim <= enemy_high) or target == position.ep_square:
                    if target >> 3 == promo_rank:
                        moves.extend(Move(square, target, p) for p in (QUEEN, ROOK, BISHOP, KNIGHT))
                    elif victim or _ep_capturable(position, square, target):
                        moves.append(Move(square, target))
        elif kind in (KNIGHT, KING):
            table = KNIGHT_TARGETS if kind == KNIGHT else KING_TARGETS
            for target in table[square]:
                victim = board[target]
                if not victim or enemy_low <= victim <= enemy_high:
                    moves.append(Move(square, target))
        else:
            ray_sets: list[tuple[tuple[int, ...], ...]] = []
            if kind in (ROOK, QUEEN):
                ray_sets.append(ROOK_RAYS[square])
            if kind in (BISHOP, QUEEN):
                ray_sets.append(BISHOP_RAYS[square])
            for rays in ray_sets:
                for ray in rays:
                    for target in ray:
                        victim = board[target]
                        if not victim:
                            moves.append(Move(square, target))
                        else:
                            if enemy_low <= victim <= enemy_high:
                                moves.append(Move(square, target))
                            break
    moves.extend(_castling_moves(position))
    return moves


def _ep_capturable(position: Position, origin: int, target: int) -> bool:
    """An en passant target requires the double-pushed enemy pawn behind it."""
    if target != position.ep_square:
        return False
    color = position.turn
    victim_square = target - 8 if color == WHITE else target + 8
    return (
        position.board[victim_square] == piece_code(1 - color, PAWN) and not position.board[target]
    )


def _castling_moves(position: Position) -> list[Move]:
    board = position.board
    color = position.turn
    rights = position.castling
    moves: list[Move] = []
    if color == WHITE:
        king_home, kside, qside = 4, CASTLE_WK, CASTLE_WQ
    else:
        king_home, kside, qside = 60, CASTLE_BK, CASTLE_BQ
    if board[king_home] != piece_code(color, KING) or not rights & (kside | qside):
        return moves
    enemy = 1 - color
    if is_attacked(board, king_home, enemy):
        return moves
    rook = piece_code(color, ROOK)
    if (
        rights & kside
        and board[king_home + 3] == rook
        and not board[king_home + 1]
        and not board[king_home + 2]
        and not is_attacked(board, king_home + 1, enemy)
        and not is_attacked(board, king_home + 2, enemy)
    ):
        moves.append(Move(king_home, king_home + 2))
    if (
        rights & qside
        and board[king_home - 4] == rook
        and not board[king_home - 1]
        and not board[king_home - 2]
        and not board[king_home - 3]
        and not is_attacked(board, king_home - 1, enemy)
        and not is_attacked(board, king_home - 2, enemy)
    ):
        moves.append(Move(king_home, king_home - 2))
    return moves


def _apply_board(position: Position, move: Move) -> list[int]:
    """Return the board after ``move`` (no legality checks)."""
    board = list(position.board)
    origin, target, promotion = move
    code = board[origin]
    kind = kind_of(code)
    board[origin] = EMPTY
    if kind == PAWN and target == position.ep_square and not board[target]:
        board[target - 8 if position.turn == WHITE else target + 8] = EMPTY
    if kind == KING and abs(target - origin) == 2:
        if target > origin:
            board[origin + 1], board[origin + 3] = board[origin + 3], EMPTY
        else:
            board[origin - 1], board[origin - 4] = board[origin - 4], EMPTY
    board[target] = piece_code(position.turn, promotion) if promotion else code
    return board


def is_legal_pseudo(position: Position, move: Move) -> bool:
    """Return whether a pseudo-legal move leaves the mover's king safe."""
    board = _apply_board(position, move)
    king_code = piece_code(position.turn, KING)
    king = (
        move.to_square if position.board[move.from_square] == king_code else board.index(king_code)
    )
    return not is_attacked(board, king, 1 - position.turn)


def legal_moves(position: Position) -> list[Move]:
    """Return every legal move in canonical sorted-UCI order."""
    moves = [m for m in pseudo_legal_moves(position) if is_legal_pseudo(position, m)]
    moves.sort(key=Move.uci)
    return moves


def has_legal_move(position: Position) -> bool:
    return any(is_legal_pseudo(position, m) for m in pseudo_legal_moves(position))


def is_capture(position: Position, move: Move) -> bool:
    if position.board[move.to_square]:
        return True
    return (
        kind_of(position.board[move.from_square]) == PAWN
        and move.to_square == position.ep_square
        and (move.to_square - move.from_square) % 8 != 0
    )


def push(position: Position, move: Move) -> Position:
    """Apply a (pseudo-)legal move and return the successor position."""
    board = _apply_board(position, move)
    origin, target, _ = move
    moved = position.board[origin]
    kind = kind_of(moved)
    castling = position.castling
    for square in (origin, target):
        mask = _CASTLING_CLEAR.get(square)
        if mask is not None:
            castling &= mask
    ep_square = -1
    if kind == PAWN and abs(target - origin) == 16:
        ep_square = (origin + target) // 2
    capture = bool(position.board[target]) or (kind == PAWN and (target - origin) % 8 != 0)
    halfmove = 0 if kind == PAWN or capture else position.halfmove_clock + 1
    fullmove = position.fullmove_number + (1 if position.turn == BLACK else 0)
    return Position(tuple(board), 1 - position.turn, castling, ep_square, halfmove, fullmove)


def legal_ep_square(position: Position) -> int:
    """Return the en passant square only if a legal en passant capture exists."""
    ep = position.ep_square
    if ep < 0:
        return -1
    pawn = piece_code(position.turn, PAWN)
    for origin in PAWN_ATTACKERS[position.turn][ep]:
        if (
            position.board[origin] == pawn
            and _ep_capturable(position, origin, ep)
            and is_legal_pseudo(position, Move(origin, ep))
        ):
            return ep
    return -1


def transposition_key(position: Position) -> tuple[tuple[int, ...], int, int, int]:
    """Identity used for repetition: board, side, castling rights, legal ep square."""
    return (position.board, position.turn, position.castling, legal_ep_square(position))


# --------------------------------------------------------------------------- FEN


def from_fen(fen: str) -> Position:
    """Parse a FEN string (standard chess)."""
    fields = fen.split()
    if len(fields) == 4:
        fields += ["0", "1"]
    if len(fields) != 6:
        raise ValueError(f"FEN needs 6 fields: {fen!r}")
    placement, side, castling_field, ep_field, half, full = fields
    rows = placement.split("/")
    if len(rows) != 8:
        raise ValueError(f"FEN placement needs 8 ranks: {fen!r}")
    board = [EMPTY] * 64
    for row_index, row in enumerate(rows):
        rank = 7 - row_index
        file = 0
        for char in row:
            if char.isdigit():
                file += int(char)
            else:
                if char not in CODE_SYMBOLS[1:]:
                    raise ValueError(f"invalid piece {char!r} in FEN")
                if file > 7:
                    raise ValueError(f"FEN rank overflow: {fen!r}")
                board[rank * 8 + file] = CODE_SYMBOLS.index(char)
                file += 1
        if file != 8:
            raise ValueError(f"FEN rank {rank + 1} has {file} files: {fen!r}")
    if side not in ("w", "b"):
        raise ValueError(f"invalid side to move {side!r}")
    rights = 0
    if castling_field != "-":
        for char in castling_field:
            if char not in "KQkq":
                raise ValueError(f"unsupported castling field {castling_field!r}")
            rights |= {"K": CASTLE_WK, "Q": CASTLE_WQ, "k": CASTLE_BK, "q": CASTLE_BQ}[char]
    rights = clean_castling_rights(board, rights)
    ep = -1 if ep_field == "-" else parse_square(ep_field)
    turn = WHITE if side == "w" else BLACK
    if ep >= 0 and (ep >> 3) != (5 if turn == WHITE else 2):
        raise ValueError(f"impossible en passant square {ep_field!r}")
    return Position(tuple(board), turn, rights, ep, int(half), int(full))


def clean_castling_rights(board: list[int] | tuple[int, ...], rights: int) -> int:
    """Drop rights whose king or rook is not on its original square."""
    checks = (
        (CASTLE_WK, 4, piece_code(WHITE, KING), 7, piece_code(WHITE, ROOK)),
        (CASTLE_WQ, 4, piece_code(WHITE, KING), 0, piece_code(WHITE, ROOK)),
        (CASTLE_BK, 60, piece_code(BLACK, KING), 63, piece_code(BLACK, ROOK)),
        (CASTLE_BQ, 60, piece_code(BLACK, KING), 56, piece_code(BLACK, ROOK)),
    )
    for flag, king_sq, king, rook_sq, rook in checks:
        if rights & flag and (board[king_sq] != king or board[rook_sq] != rook):
            rights &= ~flag
    return rights


def to_fen(position: Position, *, en_passant: str = "legal") -> str:
    """Serialize to FEN; ``en_passant`` is ``"legal"`` (default) or ``"fen"``.

    ``"legal"`` writes the en passant square only when a legal en passant
    capture exists; ``"fen"`` writes it after every double pawn push
    (GCH-ENC-004 makes the convention explicit).
    """
    rows = []
    for rank in range(7, -1, -1):
        row = ""
        empty = 0
        for file in range(8):
            code = position.board[rank * 8 + file]
            if code:
                if empty:
                    row += str(empty)
                    empty = 0
                row += CODE_SYMBOLS[code]
            else:
                empty += 1
        if empty:
            row += str(empty)
        rows.append(row)
    rights = (
        "".join(
            letter
            for flag, letter in (
                (CASTLE_WK, "K"),
                (CASTLE_WQ, "Q"),
                (CASTLE_BK, "k"),
                (CASTLE_BQ, "q"),
            )
            if position.castling & flag
        )
        or "-"
    )
    if en_passant == "legal":
        ep = legal_ep_square(position)
    elif en_passant == "fen":
        ep = position.ep_square
    else:
        raise ValueError(f"unknown en passant convention {en_passant!r}")
    ep_text = square_name(ep) if ep >= 0 else "-"
    side = "w" if position.turn == WHITE else "b"
    return (
        f"{'/'.join(rows)} {side} {rights} {ep_text} "
        f"{position.halfmove_clock} {position.fullmove_number}"
    )


def starting_position() -> Position:
    return from_fen(STARTING_FEN)


# ------------------------------------------------------------------- material


def has_insufficient_material(position: Position, color: int) -> bool:
    """Whether ``color`` cannot possibly checkmate (python-chess semantics)."""
    board = position.board
    own = [kind_of(c) for c in board if c and color_of(c) == color]
    other = [kind_of(c) for c in board if c and color_of(c) != color]
    if any(k in (PAWN, ROOK, QUEEN) for k in own):
        return False
    if KNIGHT in own:
        return len(own) <= 2 and all(k in (KING, QUEEN) for k in other)
    if BISHOP in own:
        # Every bishop on the board, of either colour, must share one square colour.
        bishop_colors = {
            ((sq & 7) + (sq >> 3)) % 2 for sq, c in enumerate(board) if c and kind_of(c) == BISHOP
        }
        return len(bishop_colors) == 1 and PAWN not in other and KNIGHT not in other
    return True


def is_insufficient_material(position: Position) -> bool:
    return has_insufficient_material(position, WHITE) and has_insufficient_material(position, BLACK)
