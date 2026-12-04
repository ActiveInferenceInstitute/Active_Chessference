"""PGN reading and writing: headers, SAN movetext, comments, NAGs and variations.

The writer emits the export format (seven-tag roster first, 80-column
movetext). The reader accepts what the writer emits plus common PGN variants:
``;`` line comments, ``$n`` NAGs, ``!``/``?`` suffix annotations and nested
``( … )`` variations. Size limits guard untrusted input (spec §22).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from gnn_chess.oracle.board import Move, Position, from_fen, push, starting_position, to_fen
from gnn_chess.oracle.notation import parse_san, san

MAX_PGN_BYTES = 1_000_000
SEVEN_TAG_ROSTER = ("Event", "Site", "Date", "Round", "White", "Black", "Result")
RESULTS = ("1-0", "0-1", "1/2-1/2", "*")
_SUFFIX_NAGS = {"!": 1, "?": 2, "!!": 3, "??": 4, "!?": 5, "?!": 6}


@dataclass(slots=True)
class GameNode:
    """A node in a PGN game tree; the root has ``move is None``."""

    move: Move | None = None
    comment: str = ""
    nags: list[int] = field(default_factory=list)
    variations: list[GameNode] = field(default_factory=list)
    starting_comment: str = ""

    def add_variation(self, move: Move, *, comment: str = "") -> GameNode:
        child = GameNode(move=move, comment=comment)
        self.variations.append(child)
        return child

    def mainline(self) -> list[GameNode]:
        nodes: list[GameNode] = []
        node = self
        while node.variations:
            node = node.variations[0]
            nodes.append(node)
        return nodes

    def mainline_moves(self) -> list[Move]:
        return [node.move for node in self.mainline() if node.move is not None]


@dataclass(slots=True)
class PGNGame:
    headers: dict[str, str] = field(default_factory=dict)
    root: GameNode = field(default_factory=GameNode)

    def start_position(self) -> Position:
        fen = self.headers.get("FEN")
        return from_fen(fen) if fen else starting_position()

    def end_position(self) -> Position:
        position = self.start_position()
        for move in self.root.mainline_moves():
            position = push(position, move)
        return position


def new_game(*, start: Position | None = None, **headers: str) -> PGNGame:
    game = PGNGame()
    for tag in SEVEN_TAG_ROSTER:
        game.headers[tag] = "?" if tag != "Result" else "*"
    game.headers.update(headers)
    if start is not None and to_fen(start) != to_fen(starting_position()):
        game.headers["SetUp"] = "1"
        game.headers["FEN"] = to_fen(start)
    return game


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _comment(text: str) -> str:
    return "{ " + text.replace("}", ")") + " }"


def write_pgn(game: PGNGame) -> str:
    """Serialize a game (headers, movetext, comments, NAGs, variations)."""
    lines = []
    ordered = [t for t in SEVEN_TAG_ROSTER if t in game.headers]
    ordered += [t for t in game.headers if t not in SEVEN_TAG_ROSTER]
    for tag in ordered:
        lines.append(f'[{tag} "{_escape(game.headers[tag])}"]')
    tokens: list[str] = []
    if game.root.starting_comment or game.root.comment:
        tokens.append(_comment(game.root.starting_comment or game.root.comment))
    _write_line(game.root, game.start_position(), tokens, force_number=True)
    tokens.append(game.headers.get("Result", "*"))
    body: list[str] = []
    line = ""
    for token in tokens:
        if line and len(line) + 1 + len(token) > 79:
            body.append(line)
            line = token
        else:
            line = f"{line} {token}" if line else token
    if line:
        body.append(line)
    return "\n".join(lines) + "\n\n" + "\n".join(body) + "\n"


def _move_number(position: Position, force: bool) -> str | None:
    if position.turn == 0:
        return f"{position.fullmove_number}."
    return f"{position.fullmove_number}..." if force else None


def _write_line(
    node: GameNode, position: Position, tokens: list[str], *, force_number: bool
) -> None:
    force = force_number
    while node.variations:
        main = node.variations[0]
        assert main.move is not None
        number = _move_number(position, force)
        if number:
            tokens.append(number)
        tokens.append(san(position, main.move))
        tokens.extend(f"${nag}" for nag in main.nags)
        if main.comment:
            tokens.append(_comment(main.comment))
        force = bool(main.comment)
        for side in node.variations[1:]:
            assert side.move is not None
            tokens.append("(")
            if side.starting_comment:
                tokens.append(_comment(side.starting_comment))
            tokens.append(_move_number(position, True) or "")
            tokens.append(san(position, side.move))
            tokens.extend(f"${nag}" for nag in side.nags)
            if side.comment:
                tokens.append(_comment(side.comment))
            _write_line(side, push(position, side.move), tokens, force_number=True)
            tokens.append(")")
            force = True
        position = push(position, main.move)
        node = main


_TOKEN_RE = re.compile(
    r"""(\{[^}]*\})|(;[^\n]*)|(\$\d+)|(\()|(\))|(1-0|0-1|1/2-1/2|\*)|(\d+\.(?:\.\.)?)|([^\s(){};]+)""",
    re.DOTALL,
)
_HEADER_RE = re.compile(r'^\[(\w+)\s+"((?:[^"\\]|\\.)*)"\]\s*$')


def read_pgn(text: str) -> PGNGame:
    """Parse one PGN game (the first in ``text``)."""
    if len(text.encode("utf-8")) > MAX_PGN_BYTES:
        raise ValueError("PGN exceeds the size limit")
    game = PGNGame()
    lines = text.lstrip("﻿").splitlines()
    index = 0
    while index < len(lines) and (not lines[index].strip() or lines[index].startswith("[")):
        match = _HEADER_RE.match(lines[index].strip())
        if match:
            value = match.group(2).replace('\\"', '"').replace("\\\\", "\\")
            game.headers[match.group(1)] = value
        elif lines[index].strip():
            raise ValueError(f"malformed PGN header: {lines[index]!r}")
        index += 1
    movetext = "\n".join(lines[index:])
    start = game.start_position()
    stack: list[tuple[GameNode, Position, GameNode, Position]] = []
    parent, position = game.root, start
    current, current_pos = game.root, start
    pending_comment: list[str] = []
    at_variation_start = False
    for match in _TOKEN_RE.finditer(movetext):
        comment, line_comment, nag, open_v, close_v, result, number, word = match.groups()
        if comment is not None or line_comment is not None:
            text_value = (comment[1:-1] if comment else line_comment[1:]).strip()
            if current is game.root and not current.variations:
                game.root.starting_comment = _join(game.root.starting_comment, text_value)
            elif at_variation_start:
                pending_comment.append(text_value)
            else:
                current.comment = _join(current.comment, text_value)
        elif nag is not None:
            current.nags.append(int(nag[1:]))
        elif open_v is not None:
            stack.append((parent, position, current, current_pos))
            current, current_pos = parent, position
            at_variation_start = True
        elif close_v is not None:
            if not stack:
                raise ValueError("unbalanced ')' in PGN")
            parent, position, current, current_pos = stack.pop()
            at_variation_start = False
        elif result is not None:
            game.headers.setdefault("Result", result)
            break
        elif number is not None:
            continue
        elif word is not None:
            suffix = ""
            while word and word[-1] in "!?":
                suffix = word[-1] + suffix
                word = word[:-1]
            move = parse_san(current_pos, word)
            parent, position = current, current_pos
            child = current.add_variation(move)
            if pending_comment:
                child.starting_comment = " ".join(pending_comment)
                pending_comment = []
            if suffix in _SUFFIX_NAGS:
                child.nags.append(_SUFFIX_NAGS[suffix])
            current, current_pos = child, push(current_pos, move)
            at_variation_start = False
    if stack:
        raise ValueError("unbalanced '(' in PGN")
    return game


def _join(existing: str, extra: str) -> str:
    return f"{existing} {extra}".strip() if existing else extra
