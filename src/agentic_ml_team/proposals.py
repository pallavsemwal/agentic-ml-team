"""A placeholder for the proposal schema, holding only what the policy needs to check.

The real schema (hypothesis, structured change, evidence) comes with plan ticket T2.3 and replaces
this one. Whatever builds a proposal must work out the cost, the approvals and the fingerprint in
code, from the change itself: an agent's own claim about them is not a check.
"""

from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum


class GatedAction(StrEnum):
    """What a proposal may do only with the user's approval (ADR 0007).

    Opening the test set is not here: no proposal can ask for it (``approvals.Gate``).
    """

    FULL_GPU_RUN = "full_gpu_run"
    DROP_COLUMN = "drop_column"
    CHANGE_SPLIT = "change_split"


@dataclass(frozen=True)
class Proposal:
    id: str
    # The same for two proposals that make the same change to the same parent (planning doc 7.2).
    fingerprint: str
    cost_usd: Decimal
    gated_actions: frozenset[GatedAction] = frozenset()
