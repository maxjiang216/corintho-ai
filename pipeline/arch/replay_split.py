"""Stable game and symmetry-invariant state partitions for replay."""

import hashlib

import numpy as np


def position_keys(states, sym_state):
    """Return the least board representation under symmetry, plus reserves."""
    keys = np.empty((len(states), 2), dtype=np.uint64)
    for start in range(0, len(states), 65536):
        rows = states[start : start + 65536]
        out = keys[start : start + len(rows)]
        out[:, 0] = np.iinfo(np.uint64).max
        for sym in sym_state:
            bits = np.packbits(
                rows[:, sym[:64]] != 0, axis=1, bitorder="little"
            )
            out[:, 0] = np.minimum(
                out[:, 0], np.ascontiguousarray(bits).view("<u8").ravel()
            )
        out[:, 1] = rows[:, 64:] @ (8 ** np.arange(6, dtype=np.uint64))
    return keys


def game_keys(states, sym_state):
    positions = position_keys(states, sym_state)
    starts = np.flatnonzero((states[:, :64] == 0).all(axis=1))
    if not len(starts) or starts[0] != 0:
        raise ValueError("Expected complete games starting at the empty board")
    games = np.empty(len(states), dtype=np.uint64)
    for first, end in zip(starts, np.r_[starts[1:], len(states)]):
        digest = hashlib.blake2b(
            positions[first:end].astype("<u8").tobytes(), digest_size=8
        )
        games[first:end] = int.from_bytes(digest.digest(), "little")
    return games


def validation_states(states, sym_state):
    # Reserve a fixed 10% across runs, independently of game assignments.
    keys = position_keys(states, sym_state)
    board = keys[:, 0] ^ (keys[:, 1] * np.uint64(0x9E3779B97F4A7C15))
    board ^= board >> np.uint64(30)
    board *= np.uint64(0xBF58476D1CE4E5B9)
    board ^= board >> np.uint64(27)
    return board % 10 == 0
