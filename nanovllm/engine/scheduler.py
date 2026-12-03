from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager

if TYPE_CHECKING:
    from nanovllm.config import Config


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.policy = config.scheduling_policy
        self.prefill_chunk_size = config.prefill_chunk_size or self.max_num_batched_tokens
        self.prefill_wait_steps = config.prefill_wait_steps
        self.steps_without_prefill = 0
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def reset_prefix_cache(self):
        if not self.is_finished():
            raise RuntimeError("The prefix cache can only be reset while the scheduler is idle")
        self.block_manager = BlockManager(len(self.block_manager.blocks), self.block_size)

    def add(self, seq: Sequence):
        if not self.waiting:
            self.steps_without_prefill = 0
        self.waiting.append(seq)

    def schedule(self) -> list[Sequence]:
        tokens = self.max_num_batched_tokens
        slots = self.max_num_seqs
        prefill_due = bool(self.waiting) and self.steps_without_prefill >= self.prefill_wait_steps

        if self.policy == "prefill_first":
            scheduled = self._schedule_prefill(tokens, slots) or self._schedule_decode(slots)
        elif self.policy == "decode_first":
            scheduled = self._schedule_prefill(tokens, slots) if prefill_due else []
            scheduled = scheduled or self._schedule_decode(min(tokens, slots))
            scheduled = scheduled or self._schedule_prefill(tokens, slots)
        else:
            # Keep one slot and up to one chunk available when prefills have waited.
            reserve = min(self.prefill_chunk_size, tokens - 1) if prefill_due else 0
            decodes = self._schedule_decode(min(tokens - reserve, slots - int(bool(reserve))))
            prefills = self._schedule_prefill(tokens - len(decodes), slots - len(decodes))
            scheduled = decodes + prefills

        if not scheduled:
            raise RuntimeError("The scheduler could not make progress. Check the request lengths and KV cache capacity.")
        if not self.waiting or any(seq.is_prefill for seq in scheduled):
            self.steps_without_prefill = 0
        else:
            self.steps_without_prefill += 1
        return scheduled

    def _schedule_prefill(self, token_budget: int, seq_budget: int) -> list[Sequence]:
        scheduled = []
        while self.waiting and token_budget and len(scheduled) < seq_budget:
            seq = self.waiting[0]
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            chunk = min(token_budget, self.prefill_chunk_size, num_tokens)
            if chunk < num_tokens and scheduled:  # Only chunk the first prefill.
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = chunk
            token_budget -= chunk
            scheduled.append(seq)
            if chunk < num_tokens:
                break
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            self.running.append(seq)
        return scheduled

    def _schedule_decode(self, limit: int) -> list[Sequence]:
        scheduled = []
        while self.running and len(scheduled) < limit:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled.append(seq)
        if self.policy == "prefill_first":
            self.running.extendleft(reversed(scheduled))
        else:
            # Rotate when a decode budget leaves some running sequences unscheduled.
            self.running.extend(scheduled)
        return scheduled

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        if self.waiting and self.waiting[0].block_table:
            # Let an admitted chunked prefill finish even when there are no free blocks.
            self.waiting.insert(1, seq)
        else:
            self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], tokens: dict[int, int]):
        for seq in seqs:
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if seq.seq_id not in tokens:
                continue
            token_id = tokens[seq.seq_id]
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
