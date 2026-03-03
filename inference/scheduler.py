"""Iteration-level (Orca-style) scheduler for continuous batching.

Manages a fixed pool of KV cache slots. Requests move through states:
  EMPTY → PREFILLING → DECODING → DONE → EMPTY
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Optional


class SlotState(enum.Enum):
    EMPTY = 0
    PREFILLING = 1
    DECODING = 2
    DONE = 3


@dataclass
class RequestSlot:
    """State for one active request in the slot pool."""

    slot_idx: int
    state: SlotState = SlotState.EMPTY
    request_id: int = -1
    prompt_ids: list[int] = field(default_factory=list)
    generated_ids: list[int] = field(default_factory=list)
    current_pos: int = 0          # next sequence position to write (prompt_len + generated)
    max_new_tokens: int = 128
    eos_token_id: Optional[int] = None
    last_token: int = -1          # most recently generated token (used as decode input)


class Scheduler:
    """Free-list slot pool for continuous batching.

    Usage:
        sched = Scheduler(max_slots=32)
        req_id = sched.add_request(prompt_ids=[1, 2, 3], max_new_tokens=64, eos_token_id=2)
        # ... prefill slot via get_prefilling_slots() ...
        sched.mark_decoding(slot_idx)
        decode_slots = sched.get_decoding_slots()
        # ... run batched decode step ...
        sched.mark_done(slot_idx)
        sched.free_slot(slot_idx)
    """

    def __init__(self, max_slots: int) -> None:
        self.max_slots = max_slots
        self._slots = [RequestSlot(slot_idx=i) for i in range(max_slots)]
        self._free: list[int] = list(range(max_slots))
        self._next_request_id = 0

    def add_request(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 128,
        eos_token_id: Optional[int] = None,
    ) -> Optional[int]:
        """Add a new request. Returns request_id, or None if all slots are full."""
        if not self._free:
            return None
        slot_idx = self._free.pop(0)
        req_id = self._next_request_id
        self._next_request_id += 1

        slot = self._slots[slot_idx]
        slot.state = SlotState.PREFILLING
        slot.request_id = req_id
        slot.prompt_ids = list(prompt_ids)
        slot.generated_ids = []
        slot.current_pos = 0
        slot.max_new_tokens = max_new_tokens
        slot.eos_token_id = eos_token_id
        slot.last_token = -1

        return req_id

    def get_slot_by_request(self, request_id: int) -> Optional[RequestSlot]:
        """Find the slot for a given request_id."""
        for slot in self._slots:
            if slot.request_id == request_id and slot.state != SlotState.EMPTY:
                return slot
        return None

    def get_prefilling_slots(self) -> list[RequestSlot]:
        """Return all slots waiting to be prefilled."""
        return [s for s in self._slots if s.state == SlotState.PREFILLING]

    def get_decoding_slots(self) -> list[RequestSlot]:
        """Return all slots in the decode phase, sorted by slot_idx for determinism."""
        return sorted(
            [s for s in self._slots if s.state == SlotState.DECODING],
            key=lambda s: s.slot_idx,
        )

    def mark_decoding(self, slot_idx: int) -> None:
        """Transition a slot from PREFILLING to DECODING after prefill is complete."""
        slot = self._slots[slot_idx]
        assert slot.state == SlotState.PREFILLING, f"Slot {slot_idx} not in PREFILLING state"
        slot.state = SlotState.DECODING
        slot.current_pos = len(slot.prompt_ids)

    def mark_done(self, slot_idx: int) -> None:
        """Mark a slot as finished generating."""
        self._slots[slot_idx].state = SlotState.DONE

    def free_slot(self, slot_idx: int) -> None:
        """Return a DONE slot to the free list."""
        slot = self._slots[slot_idx]
        assert slot.state == SlotState.DONE, f"Slot {slot_idx} not in DONE state"
        slot.state = SlotState.EMPTY
        slot.request_id = -1
        slot.prompt_ids = []
        slot.generated_ids = []
        self._free.append(slot_idx)

    @property
    def num_active(self) -> int:
        return sum(1 for s in self._slots if s.state not in (SlotState.EMPTY, SlotState.DONE))

    @property
    def num_free(self) -> int:
        return len(self._free)
