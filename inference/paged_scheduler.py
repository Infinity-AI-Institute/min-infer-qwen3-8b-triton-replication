"""Iteration-level scheduler for PagedRuntime with chunked prefill.

Manages request queues, block allocation, and SequenceMetadata construction.
Three internal queues:
  _waiting   — requests not yet started (no KV blocks allocated)
  _prefilling — requests mid-prefill (blocks allocated, chunks being processed)
  _decoding  — requests generating tokens one step at a time

Each step produces up to `chunk_size` prefill tokens per prefilling sequence,
interleaved with one decode token per decoding sequence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import torch

from inference.kernels.paged_kv_cache import PagedKVCache
from inference.models.qwen_paged import SequenceMetadata


class SeqStatus(Enum):
    WAITING = "waiting"
    PREFILLING = "prefilling"
    DECODING = "decoding"
    DONE = "done"


@dataclass
class PagedSeqState:
    seq_id: int
    prompt_ids: list[int]
    generated_ids: list[int] = field(default_factory=list)
    status: SeqStatus = SeqStatus.WAITING
    max_new_tokens: int = 128
    eos_token_id: Optional[int] = None
    prefill_offset: int = 0   # how many prompt tokens have been written to cache
    temperature: float = 0.0  # 0.0 = greedy (argmax); >0 = temperature sampling
    top_p: float = 1.0        # nucleus sampling threshold (1.0 = disabled)
    top_k: int = -1           # top-k filtering (-1 = disabled)

    @property
    def last_token(self) -> int:
        """Most recently generated token (or last prompt token if none generated)."""
        return self.generated_ids[-1] if self.generated_ids else self.prompt_ids[-1]

    @property
    def remaining_prefill(self) -> int:
        return len(self.prompt_ids) - self.prefill_offset


class PagedScheduler:
    """Iteration-level scheduler with chunked prefill.

    Usage::

        sched = PagedScheduler(kv_cache, device="cuda", chunk_size=512)
        req_id = sched.add_request(prompt_ids=[1, 2, 3], max_new_tokens=64)

        while sched.has_work():
            meta, tids, pos, pf_seqs, is_last, dec_seqs = sched.schedule()
            logits = model.forward_paged(tids, pos, kv_cache, meta)
            new_tokens = logits.argmax(-1).tolist()  # one per output seq
            completed = sched.on_step_complete(pf_seqs, is_last, dec_seqs, new_tokens)
    """

    def __init__(
        self,
        kv_cache: PagedKVCache,
        device: str = "cuda",
        chunk_size: int = 512,
        max_concurrent_seqs: int = 0,   # 0 = unlimited (fill KV cache); set to
                                         # cuda_graph_batch_size for fixed-batch mode
        max_prefill_tokens: int = 0,     # 0 = unlimited; cap total prefill tokens
                                         # per step (= vLLM max_num_batched_tokens)
        enable_prefix_cache: bool = True,
    ) -> None:
        self.kv_cache = kv_cache
        self.device = device
        self.chunk_size = chunk_size
        self.max_concurrent_seqs = max_concurrent_seqs
        self.max_prefill_tokens = max_prefill_tokens
        self.enable_prefix_cache = enable_prefix_cache
        self._waiting: list[PagedSeqState] = []
        self._prefilling: list[PagedSeqState] = []   # blocks allocated, mid-prefill
        self._decoding: dict[int, PagedSeqState] = {}  # seq_id → state
        self._decoding_version: int = 0  # incremented whenever _decoding is modified;
                                         # read by _run_decode_cb to skip tuple(seq_ids)
        # iter67: cache seq_id list for advance_seq_lens — avoids [seq.seq_id for seq in ...]
        # list comprehension (~5-7µs for 88 seqs) on every stable decode step.
        self._advance_seq_ids: list = []
        self._advance_seq_ids_version: int = -1  # _decoding_version when cache was built
        # iter68: precomputed minimum tokens remaining across all decode seqs.
        # When > 1, no seq can complete this step → skip per-seq done-checks entirely.
        # Only valid when _all_no_eos=True (eos_token_id is None for every decode seq);
        # any seq with an EOS token forces the slow path to catch early termination.
        self._min_remaining: int = 0     # 0 = must recompute; set when _advance_seq_ids rebuilt
        self._all_no_eos: bool = False   # True when every current decode seq has eos_token_id=None
        # iter69: deferred advance counter — fast-path steps skip advance_seq_lens (safe:
        # _seq_lens is only read by get_seq_len on composition-change steps, which never
        # occur while _min_remaining > 1).  Applied as a batched n_new at slow-path time.
        self._pending_advance: int = 0   # steps not yet flushed to _seq_lens
        self._next_id = 0

        # Pure-decode tensor cache: for steps where the batch composition is
        # unchanged and no prefill is active, these tensors are constant.
        # Caching avoids torch.tensor() allocation overhead per step.
        self._cached_block_tables: "torch.Tensor | None" = None
        self._cached_bt_key: "tuple | None" = None   # tuple(seq_ids) when cached
        self._cached_tok2seq: "torch.Tensor | None" = None
        self._cached_cu:      "torch.Tensor | None" = None

        # Prefix cache uses an OrderedDict for LRU eviction: oldest entries are
        # evicted first when memory is low, matching vLLM's prefix cache behaviour.
        # Without eviction, pinned blocks accumulate indefinitely and cause OOM.
        # Prefix KV cache: maps hash(prompt_ids) → pinned block IDs.
        # OrderedDict gives insertion-order iteration for LRU eviction (oldest first).
        # When memory is low, the oldest (least recently added) entry is evicted.
        import collections
        self._prefix_cache: "collections.OrderedDict[int, list[int]]" = collections.OrderedDict()
        self._prefix_lens:  "dict[int, int]" = {}  # hash → n_prefix_tokens

    def add_request(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 128,
        eos_token_id: Optional[int] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = -1,
    ) -> int:
        """Enqueue a new request. Returns seq_id."""
        seq_id = self._next_id
        self._next_id += 1
        self._waiting.append(
            PagedSeqState(
                seq_id=seq_id,
                prompt_ids=list(prompt_ids),
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
        )
        return seq_id

    def has_work(self) -> bool:
        return bool(self._waiting) or bool(self._prefilling) or bool(self._decoding)

    def schedule(
        self,
    ) -> tuple[
        SequenceMetadata,
        torch.Tensor,           # token_ids [total_tokens]
        torch.Tensor,           # positions [total_tokens]
        list[PagedSeqState],    # prefill_seqs (front of flat input)
        list[bool],             # is_last_chunk per prefill seq
        list[PagedSeqState],    # decode_seqs (back of flat input)
    ]:
        """Build the next step's mixed batch.

        Step 1: Promote WAITING → _prefilling if blocks are available.
        Step 2: For each _prefilling seq, contribute the next chunk of tokens.
        Step 3: For each _decoding seq, contribute one decode token.
        """
        device = self.device
        kv = self.kv_cache

        # ── Step 1: promote WAITING → _prefilling (or decode via prefix cache) ─
        # iter108: sort waiting queue by max_new_tokens DESCENDING.
        # Admit long-generating sequences first so they start early and finish
        # while the batch is still full.  Short-generating sequences are admitted
        # last → they complete last during the drain phase, keeping the drain
        # short (fewer remaining tokens when the batch starts to shrink).
        # With uniform OSL in [512,1024] and conc=88: drain shrinks from ~1024
        # to ~512 steps, saving ~6s (~4.5% of benchmark time).
        if len(self._waiting) > 1:
            self._waiting.sort(key=lambda s: s.max_new_tokens, reverse=True)
        # Honour max_concurrent_seqs cap (matches vLLM's --max-num-seqs)
        cap = self.max_concurrent_seqs or 10**9
        remaining_waiting: list[PagedSeqState] = []
        for seq in self._waiting:
            current_active = len(self._prefilling) + len(self._decoding)
            if current_active >= cap:
                remaining_waiting.append(seq)
                continue
            n_total = len(seq.prompt_ids) + seq.max_new_tokens
            n_blocks_needed = (n_total + kv.block_size - 1) // kv.block_size
            if kv.num_free_blocks < n_blocks_needed:
                # Not enough free blocks — try evicting LRU prefix cache entries.
                # This prevents starvation when the prefix cache has accumulated many
                # pinned blocks across multiple warmup/measurement phases.
                if self.enable_prefix_cache and self._prefix_cache:
                    active_hashes = {
                        hash(tuple(s.prompt_ids))
                        for s in list(self._decoding.values()) + list(self._prefilling)
                    }
                    for old_ph in list(self._prefix_cache.keys()):
                        if kv.num_free_blocks >= n_blocks_needed:
                            break
                        if old_ph in active_hashes:
                            continue
                        old_blocks = self._prefix_cache.pop(old_ph)
                        self._prefix_lens.pop(old_ph, None)
                        kv._allocator.free(old_blocks)
                if kv.num_free_blocks < n_blocks_needed:
                    remaining_waiting.append(seq)
                    continue

            # Check prefix cache: if an identical prompt was already prefilled,
            # copy its pinned KV blocks and skip recomputing the prefill entirely.
            prompt_hash = hash(tuple(seq.prompt_ids))
            pinned_blocks = self._prefix_cache.get(prompt_hash) if self.enable_prefix_cache else None

            if pinned_blocks is not None:
                # Block-sharing: point this seq's block table at the SAME physical
                # prefix blocks (no KV copy needed).  Only allocate the decode portion.
                # All seqs sharing the prefix read identical data → H100 L2 cache
                # (50MB) serves 31 of 32 reads from cache instead of HBM.
                n_prefix       = self._prefix_lens[prompt_hash]
                n_decode_blks  = (seq.max_new_tokens + kv.block_size - 1) // kv.block_size
                if kv.num_free_blocks < n_decode_blks:
                    remaining_waiting.append(seq)
                    continue
                decode_blks = kv._allocator.allocate(n_decode_blks)
                kv._block_tables[seq.seq_id] = list(pinned_blocks) + decode_blks
                kv._seq_lens[seq.seq_id]     = n_prefix
                seq.prefill_offset = len(seq.prompt_ids)
                seq.status = SeqStatus.DECODING
                self._decoding[seq.seq_id] = seq
                self._decoding_version += 1
            else:
                kv.allocate_seq(seq.seq_id, n_total)
                seq.status = SeqStatus.PREFILLING
                self._prefilling.append(seq)
        self._waiting = remaining_waiting

        # ── Step 2: build prefill contributions ──────────────────────────────
        # Cap total prefill tokens per step (= vLLM's max_num_batched_tokens).
        # Without this, N concurrent sequences × chunk_size tokens can exceed
        # GPU scratch memory during large prefill batches.
        if self.max_prefill_tokens > 0 and self._prefilling:
            max_seqs = max(1, self.max_prefill_tokens // self.chunk_size)
            prefill_seqs: list[PagedSeqState] = list(self._prefilling)[:max_seqs]
        else:
            prefill_seqs: list[PagedSeqState] = list(self._prefilling)
        is_last_chunk: list[bool] = []
        prefill_query_lens: list[int] = []
        prefill_context_lens: list[int] = []
        flat_tids: list[int] = []
        flat_pos: list[int] = []
        tok2seq: list[int] = []

        for local_idx, seq in enumerate(prefill_seqs):
            start = seq.prefill_offset
            chunk_len = min(self.chunk_size, seq.remaining_prefill)
            is_last = (chunk_len == seq.remaining_prefill)

            flat_tids.extend(seq.prompt_ids[start : start + chunk_len])
            flat_pos.extend(range(start, start + chunk_len))
            tok2seq.extend([local_idx] * chunk_len)
            prefill_query_lens.append(chunk_len)
            prefill_context_lens.append(start)
            is_last_chunk.append(is_last)

        # ── Step 3: decode seqs ───────────────────────────────────────────────
        decode_seqs: list[PagedSeqState] = list(self._decoding.values())
        n_prefill = len(prefill_seqs)

        for local_raw, seq in enumerate(decode_seqs):
            local_idx = n_prefill + local_raw
            ctx = kv.get_seq_len(seq.seq_id)
            flat_tids.append(seq.last_token)
            flat_pos.append(ctx)
            tok2seq.append(local_idx)

        # ── cu_seqlens for prefill ────────────────────────────────────────────
        cu = [0]
        for ql in prefill_query_lens:
            cu.append(cu[-1] + ql)

        # ── block_tables ──────────────────────────────────────────────────────
        all_seqs = prefill_seqs + decode_seqs
        global_seq_ids = [s.seq_id for s in all_seqs]

        # Cache block_tables across pure decode steps: the block table is
        # constant during decode (blocks were pre-allocated at prefill time).
        # Building it fresh allocates 33 GPU tensors per step — ~0.54ms wasted.
        # Invalidate whenever prefill is active or the batch composition changes.
        bt_key = tuple(global_seq_ids) if not prefill_seqs else None
        # Evaluate cache hit BEFORE updating _cached_bt_key: the tok2seq cache
        # must use the same hit/miss result, otherwise a block_tables miss would
        # set _cached_bt_key to bt_key and then the tok2seq check would falsely
        # see a "hit" — causing stale (shorter) tok2seq to be used for a larger
        # batch, producing tok2seq OOB reads in the Triton write_kv kernel.
        bt_cache_hit = (bt_key is not None and bt_key == self._cached_bt_key)
        if bt_cache_hit:
            block_tables = self._cached_block_tables
        else:
            if global_seq_ids:
                max_blocks = max(len(kv._block_tables[sid]) for sid in global_seq_ids)
            else:
                max_blocks = 1
            block_tables = kv.get_block_tables_tensor(global_seq_ids, max_blocks=max_blocks)
            self._cached_block_tables = block_tables
            self._cached_bt_key = bt_key

        decode_ctx_lens = [kv.get_seq_len(s.seq_id) for s in decode_seqs]

        token_ids_t = torch.tensor(flat_tids, dtype=torch.int64,  device=device)
        positions_t  = torch.tensor(flat_pos,  dtype=torch.int64,  device=device)

        # tok2seq and cu are CONSTANT for pure decode (tok2seq = [0..B-1], cu = [0]).
        # Cache them so we skip torch.tensor() allocation on every step.
        # Use bt_cache_hit (computed before _cached_bt_key was updated) so a
        # block_tables cache miss also triggers a fresh tok2seq rebuild.
        if bt_cache_hit and self._cached_tok2seq is not None:
            tok2seq_t = self._cached_tok2seq
            cu_t      = self._cached_cu
        else:
            tok2seq_t = torch.tensor(tok2seq, dtype=torch.int32, device=device)
            cu_t      = torch.tensor(cu,      dtype=torch.int32, device=device)
            if bt_key is not None:
                self._cached_tok2seq = tok2seq_t
                self._cached_cu      = cu_t

        meta = SequenceMetadata(
            prefill_seq_ids=[s.seq_id for s in prefill_seqs],
            prefill_query_lens=prefill_query_lens,
            prefill_context_lens=prefill_context_lens,
            decode_seq_ids=[s.seq_id for s in decode_seqs],
            decode_context_lens=decode_ctx_lens,
            block_tables=block_tables,
            token_to_seq=tok2seq_t,
            token_positions=positions_t.to(torch.int32),
            cu_prefill_seqlens=cu_t,
            prefill_is_last_chunk=is_last_chunk,
        )

        return meta, token_ids_t, positions_t, prefill_seqs, is_last_chunk, decode_seqs

    def on_step_complete(
        self,
        prefill_seqs: list[PagedSeqState],
        is_last_chunk: list[bool],
        decode_seqs: list[PagedSeqState],
        new_tokens: list[int],  # one per output position: last-chunk-prefill first, then decode
    ) -> list[tuple[int, list[int]]]:
        """Update scheduler state after one step.

        new_tokens has one entry per:
          - last-chunk prefill sequence (in prefill_seqs order), then
          - each decode sequence (in decode_seqs order)

        Returns list of (seq_id, all_token_ids) for completed sequences.
        """
        completed: list[tuple[int, list[int]]] = []
        tok_cursor = 0

        # ── Prefill sequences ─────────────────────────────────────────────────
        for i, seq in enumerate(prefill_seqs):
            chunk_len = min(self.chunk_size, len(seq.prompt_ids) - seq.prefill_offset)
            self.kv_cache.advance_seq_lens([seq.seq_id], n_new=chunk_len)
            seq.prefill_offset += chunk_len

            if is_last_chunk[i]:
                # Final chunk: consume a sampled token
                tok = new_tokens[tok_cursor]
                tok_cursor += 1
                seq.generated_ids.append(tok)

                done = (
                    (seq.eos_token_id is not None and tok == seq.eos_token_id)
                    or len(seq.generated_ids) >= seq.max_new_tokens
                )

                self._prefilling = [s for s in self._prefilling if s is not seq]

                # Register this sequence as a prefix cache source (first time only).
                # Pin its prefix blocks so they survive beyond this sequence's completion.
                # LRU eviction: if memory is low, evict the oldest prefix entries
                # (those with no active sequences referencing them) until there is
                # enough room.  This matches vLLM's prefix-cache behaviour and prevents
                # the unbounded memory growth that otherwise causes OOM.
                if self.enable_prefix_cache:
                    ph = hash(tuple(seq.prompt_ids))
                    if ph not in self._prefix_cache:
                        n_prefix = len(seq.prompt_ids)
                        n_blocks  = (n_prefix + self.kv_cache.block_size - 1) // self.kv_cache.block_size
                        pinned    = list(self.kv_cache._block_tables[seq.seq_id][:n_blocks])

                        # LRU eviction: free oldest cache entries until we have
                        # enough headroom (keep at least n_blocks + a small buffer).
                        kv = self.kv_cache
                        active_hashes = {
                            hash(tuple(s.prompt_ids))
                            for s in list(self._decoding.values()) + list(self._prefilling)
                        }
                        target_free = n_blocks + 1
                        evict_iter = iter(list(self._prefix_cache.keys()))
                        while kv.num_free_blocks < target_free:
                            try:
                                old_ph = next(evict_iter)
                            except StopIteration:
                                break  # nothing left to evict
                            if old_ph in active_hashes:
                                continue  # skip entries still in use
                            old_blocks = self._prefix_cache.pop(old_ph)
                            self._prefix_lens.pop(old_ph, None)
                            kv._allocator.free(old_blocks)

                        # Pin new entry if we have room
                        if kv.num_free_blocks >= n_blocks:
                            self._prefix_cache[ph] = pinned
                            self._prefix_lens[ph]  = n_prefix
                            pinned_set = set(pinned)
                            kv._allocator._free = [
                                b for b in kv._allocator._free if b not in pinned_set
                            ]

                if done:
                    seq.status = SeqStatus.DONE
                    completed.append((seq.seq_id, seq.generated_ids))
                    # Free only non-pinned blocks
                    if self.enable_prefix_cache:
                        ph = hash(tuple(seq.prompt_ids))
                        pinned_set = set(self._prefix_cache.get(ph, []))
                    else:
                        pinned_set = set()
                    if pinned_set:
                        all_blocks  = self.kv_cache._block_tables.pop(seq.seq_id, [])
                        non_pinned  = [b for b in all_blocks if b not in pinned_set]
                        self.kv_cache._allocator.free(non_pinned)
                        self.kv_cache._seq_lens.pop(seq.seq_id, None)
                    else:
                        self.kv_cache.free_seq(seq.seq_id)
                else:
                    seq.status = SeqStatus.DECODING
                    self._decoding[seq.seq_id] = seq
                    self._decoding_version += 1
            # else: partial chunk — seq stays in _prefilling, no token consumed

        # ── Decode sequences ──────────────────────────────────────────────────
        # iter66: batch-advance all decode seq_lens in one call (vs 88 × 1-element calls).
        # Completing seqs have their _seq_lens popped by free_seq() below — safe to
        # advance them first because the incremented value is discarded on free.
        # iter67: cache the seq_id list — reuse when _decoding_version unchanged
        # (no completions/admissions since last step), saving ~5-7µs/step.
        # iter68: precompute _min_remaining; when >1 and all seqs have no EOS check,
        # skip per-seq done-checks entirely (just batch-append tokens).  Eliminates
        # ~50µs/step of Python overhead for 88 seqs on the ~99.9% of steps where no
        # completion is imminent (e.g. all 88 seqs have OSL=1024 → 1023 skip steps).
        if decode_seqs:
            if self._decoding_version != self._advance_seq_ids_version:
                self._advance_seq_ids         = [seq.seq_id for seq in decode_seqs]
                self._advance_seq_ids_version = self._decoding_version
                # Recompute fast-path eligibility on composition change.
                self._all_no_eos    = all(seq.eos_token_id is None for seq in decode_seqs)
                self._min_remaining = (
                    min(seq.max_new_tokens - len(seq.generated_ids) for seq in decode_seqs)
                    if self._all_no_eos else 0
                )
                # Composition only changes after slow-path steps (_pending_advance was reset
                # there), so this defensive reset should always be a no-op.
                self._pending_advance = 0
            # iter68 + iter69 fast path: when no completion is possible this step,
            # skip both per-seq done-checks AND advance_seq_lens.  _seq_lens is only
            # read by kv.get_seq_len() on composition-change steps (_skip_bt=False in
            # _run_decode_cb), which cannot occur while _min_remaining > 1.  Track the
            # skipped advances in _pending_advance; flush batched at slow-path time.
            if tok_cursor == 0 and self._min_remaining > 1:
                for seq, tok in zip(decode_seqs, new_tokens):
                    seq.generated_ids.append(tok)
                self._min_remaining  -= 1
                self._pending_advance += 1
                return completed  # always empty on this path
            # Slow path: flush all deferred advances + this step's advance in one call.
            self.kv_cache.advance_seq_lens(self._advance_seq_ids,
                                           n_new=self._pending_advance + 1)
            self._pending_advance = 0
        for seq in decode_seqs:
            tok = new_tokens[tok_cursor]
            tok_cursor += 1
            seq.generated_ids.append(tok)
            # advance_seq_lens called above (batched with pending); skip per-seq call.

            done = (
                (seq.eos_token_id is not None and tok == seq.eos_token_id)
                or len(seq.generated_ids) >= seq.max_new_tokens
            )

            if done:
                seq.status = SeqStatus.DONE
                # iter125: return generated_ids only (not prompt_ids + generated_ids).
                # Consistent with the prefill completion path (line ~417).
                # Saves ~6144-element list copy per completion AND reduces
                # tokenizer.decode() from ~6912 to ~768 tokens (90% less work).
                completed.append((seq.seq_id, seq.generated_ids))
                # For block-sharing seqs the block table contains pinned prefix blocks
                # that must not be freed.  Free only the non-pinned decode portion.
                if self.enable_prefix_cache:
                    ph         = hash(tuple(seq.prompt_ids))
                    pinned_set = set(self._prefix_cache.get(ph, []))
                else:
                    pinned_set = set()
                if pinned_set:
                    all_blks   = self.kv_cache._block_tables.pop(seq.seq_id, [])
                    free_blks  = [b for b in all_blks if b not in pinned_set]
                    self.kv_cache._allocator.free(free_blks)
                    self.kv_cache._seq_lens.pop(seq.seq_id, None)
                else:
                    self.kv_cache.free_seq(seq.seq_id)
                self._decoding.pop(seq.seq_id, None)
                self._decoding_version += 1
            # else: seq stays in _decoding (was already there)

        return completed

    def on_speculative_step_complete(
        self,
        decode_seqs: list[PagedSeqState],
        tokens_per_seq: list[list[int]],   # variable-length accepted tokens per seq
        n_accepted_per_seq: list[int],     # how many tokens accepted per seq (1..K+1)
    ) -> list[tuple[int, list[int]]]:
        """Handle multi-token acceptance from speculative decoding.

        Unlike on_step_complete, each sequence may have accepted a different
        number of tokens (1 to K+1).  KV cache seq_lens are advanced by
        n_accepted per sequence.
        """
        completed: list[tuple[int, list[int]]] = []

        # Advance KV cache seq_lens per sequence (variable amounts)
        for seq, n_acc in zip(decode_seqs, n_accepted_per_seq):
            # Flush any pending deferred advances first, then add this step's advance.
            total_advance = self._pending_advance + n_acc
            self.kv_cache.advance_seq_lens([seq.seq_id], n_new=total_advance)
        self._pending_advance = 0

        # Append accepted tokens and check completion
        for seq, tokens, n_acc in zip(decode_seqs, tokens_per_seq, n_accepted_per_seq):
            seq.generated_ids.extend(tokens)

            done = len(seq.generated_ids) >= seq.max_new_tokens
            if seq.eos_token_id is not None:
                for t in tokens:
                    if t == seq.eos_token_id:
                        done = True
                        break

            if done:
                # Truncate to max_new_tokens if overshot
                if len(seq.generated_ids) > seq.max_new_tokens:
                    seq.generated_ids = seq.generated_ids[:seq.max_new_tokens]
                seq.status = SeqStatus.DONE
                # iter125: generated_ids only (matches on_step_complete).
                completed.append((seq.seq_id, seq.generated_ids))
                if self.enable_prefix_cache:
                    ph = hash(tuple(seq.prompt_ids))
                    pinned_set = set(self._prefix_cache.get(ph, []))
                else:
                    pinned_set = set()
                if pinned_set:
                    all_blks = self.kv_cache._block_tables.pop(seq.seq_id, [])
                    free_blks = [b for b in all_blks if b not in pinned_set]
                    self.kv_cache._allocator.free(free_blks)
                    self.kv_cache._seq_lens.pop(seq.seq_id, None)
                else:
                    self.kv_cache.free_seq(seq.seq_id)
                self._decoding.pop(seq.seq_id, None)
                self._decoding_version += 1

        # Invalidate cached state (composition and/or seq_lens changed)
        self._advance_seq_ids_version = -1
        self._min_remaining = 0
        self._all_no_eos = False

        return completed

    def _copy_prefix_kv_from_blocks(
        self, src_block_ids: list[int], dst_seq_id: int, n_tokens: int
    ) -> None:
        """Copy KV from pinned prefix blocks to a new sequence's allocated blocks.

        src_block_ids: the pinned block IDs storing the prefix KV
        dst_seq_id:    the new sequence receiving the copy
        n_tokens:      number of prefix tokens (= len(prompt_ids))
        """
        kv = self.kv_cache
        n_blocks = len(src_block_ids)

        dst_blk_ids = kv._block_tables[dst_seq_id][:n_blocks]

        src_t = torch.tensor(src_block_ids, dtype=torch.int64, device=kv.key_cache.device)
        dst_t = torch.tensor(dst_blk_ids,   dtype=torch.int64, device=kv.key_cache.device)

        # Vectorized copy across all layers in a single GPU operation
        kv.key_cache[:, dst_t] = kv.key_cache[:, src_t]
        kv.val_cache[:, dst_t] = kv.val_cache[:, src_t]

        # Mark dst as having the full prefix in its KV cache
        kv._seq_lens[dst_seq_id] = n_tokens

    @property
    def num_waiting(self) -> int:
        return len(self._waiting)

    @property
    def num_prefilling(self) -> int:
        return len(self._prefilling)

    @property
    def num_decoding(self) -> int:
        return len(self._decoding)
