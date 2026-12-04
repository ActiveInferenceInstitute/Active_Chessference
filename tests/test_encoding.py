"""Encoders and features: round trips and colour-flip antisymmetry (spec §4, §11.3)."""

from __future__ import annotations

import numpy as np

from gnn_chess.encode.features import FEATURE_NAMES, features, flip
from gnn_chess.encode.square_factor import FACTOR_SIZES, decode, encode
from gnn_chess.oracle import from_fen, legal_moves, perft, to_fen
from gnn_chess.oracle.board import Position


def test_factor_sizes() -> None:
    assert len(FACTOR_SIZES) == 68
    assert all(size == 13 for _, size in FACTOR_SIZES[:64])
    assert [size for _, size in FACTOR_SIZES[64:]] == [2, 16, 9, 11]


def test_encode_decode_roundtrip(sample_positions: list[Position]) -> None:
    for position in sample_positions:
        indices = encode(position)
        assert all(0 <= v < size for v, (_, size) in zip(indices, FACTOR_SIZES, strict=True))
        assert encode(decode(indices)) == indices


def test_features_are_antisymmetric_under_colour_flip(sample_positions: list[Position]) -> None:
    for position in sample_positions:
        assert np.allclose(features(flip(position)), -features(position)), to_fen(position)
        assert len(features(position)) == len(FEATURE_NAMES)


def test_flip_is_an_involution_that_preserves_move_counts(sample_positions: list[Position]) -> None:
    for position in sample_positions[:20]:
        flipped = flip(position)
        assert flip(flipped) == position
        assert len(legal_moves(flipped)) == len(legal_moves(position))
        assert perft(flipped, 2) == perft(position, 2)


def test_material_feature() -> None:
    position = from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")
    assert features(position)[0] == 9.0
