"""One-shot approvals for restricted zones.

Only the harness (after a human says yes) can grant an approval; the LLM has
no tool argument that bypasses this check. Each grant is consumed by exactly
one matching skill call.
"""

from __future__ import annotations

from collections import Counter
from typing import Literal

Action = Literal["move", "pick", "place"]


class ApprovalLedger:
    def __init__(self) -> None:
        self._grants: Counter[tuple[str, str]] = Counter()

    def grant(self, zone: str, action: Action, uses: int = 1) -> None:
        if uses < 1:
            raise ValueError("uses must be >= 1")
        self._grants[(zone, action)] += uses

    def consume(self, zone: str, action: Action) -> bool:
        key = (zone, action)
        if self._grants[key] <= 0:
            return False
        self._grants[key] -= 1
        return True

    def outstanding(self) -> dict[str, int]:
        return {f"{z}:{a}": n for (z, a), n in self._grants.items() if n > 0}

    def revoke_all(self) -> None:
        self._grants.clear()
