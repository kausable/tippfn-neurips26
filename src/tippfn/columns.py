"""Column layout of the released training shards and evaluation sets.

Every released file stores rows of ``values`` whose columns are named in a
``columns`` array. Two columns identify a row, ``episode_id`` and ``time``; all
other columns are the *payload*: the relative distance to the critical point
(RDTC) and the observed signals. The order of the payload columns is part of the
format: the preprocessing selects and lays out columns in payload order, as the
code used for the paper did.
"""

from __future__ import annotations

from dataclasses import dataclass

EPISODE_ID = "episode_id"
TIME = "time"
RDTC = "rel_distance_to_crit"

NUM_DYNAMIC = 14
TRAIN_COLUMNS = (
    EPISODE_ID,
    TIME,
    RDTC,
    "x",
    "y",
    *(f"dynamic_{i}" for i in range(NUM_DYNAMIC)),
)


@dataclass(frozen=True)
class ColumnLayout:
    """Named column groups of a ``values`` array.

    Payload indices count payload columns only (ids excluded), in file order.
    """

    names: tuple[str, ...]

    def __post_init__(self) -> None:
        missing = {EPISODE_ID, TIME, RDTC} - set(self.names)
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")

    @property
    def episode_col(self) -> int:
        return self.names.index(EPISODE_ID)

    @property
    def time_col(self) -> int:
        return self.names.index(TIME)

    @property
    def payload(self) -> list[int]:
        """Positions of the payload columns in ``names``."""
        return [i for i, n in enumerate(self.names) if n not in (EPISODE_ID, TIME)]

    @property
    def payload_names(self) -> list[str]:
        return [self.names[i] for i in self.payload]

    @property
    def rdtc(self) -> int:
        """Payload index of the RDTC column."""
        return self.payload_names.index(RDTC)

    @property
    def dynamic(self) -> list[int]:
        """Payload indices of the ``dynamic_*`` state variables."""
        return [i for i, n in enumerate(self.payload_names) if n.startswith("dynamic_")]

    def payload_indices(self, names: list[str]) -> list[int]:
        """Sorted payload indices of ``names`` (the order the preprocessing uses)."""
        payload = self.payload_names
        unknown = [n for n in names if n not in payload]
        if unknown:
            raise ValueError(f"unknown payload columns: {unknown}")
        return sorted({payload.index(n) for n in names})
