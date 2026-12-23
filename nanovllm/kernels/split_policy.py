"""Offline Split-KV choices for homogeneous Qwen3-0.6B decode batches."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

from nanovllm.kernels.dispatch import NORM_MODES


FORMAT = "qwen3-16q-8kv-d128-page256-v1"
BACKENDS = ("cuda", "both")
SPLITS = (1, 2, 4, 8)


@dataclass(frozen=True, slots=True)
class SplitPolicy:
    choices: dict[tuple[int, int], int]

    @classmethod
    def load(cls, path, *, device: str, dtype: str, backend: str, q_per_cta: int = 1,
             norm_mode: str = "eager"):
        """Validate the table once during engine setup. Do not read a GPU in select."""
        table = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(table, dict) or table.get("format") != FORMAT:
            raise ValueError("Unsupported split policy or layout")
        if backend not in BACKENDS or dtype not in ("torch.float16", "torch.bfloat16") or not device:
            raise ValueError("Unsupported split policy configuration")
        for field, expected in (("device", device), ("dtype", dtype), ("backend", backend)):
            if table.get(field) != expected:
                raise ValueError(f"Split policy {field} mismatch: expected {expected!r}, got {table.get(field)!r}")

        # Legacy grids were exclusively one-head-per-block.
        heads = table.get("q_per_cta", 1)
        if type(heads) is not int or heads not in (1, 2) or heads != q_per_cta:
            raise ValueError("Split policy q_per_cta mismatch")
        if norm_mode not in NORM_MODES or table.get("norm_mode", "eager") != norm_mode:
            raise ValueError("Split policy norm_mode mismatch")
        rows = table.get("choices")
        if not isinstance(rows, list) or not rows:
            raise ValueError("Split policy requires a non-empty choices list")
        choices = {}
        for row in rows:
            if not isinstance(row, list) or len(row) != 3 or any(type(x) is not int for x in row):
                raise ValueError("Expected integer [batch, length, splits] in split policy")
            batch, length, splits = row
            if min(batch, length) < 1 or splits not in SPLITS or (batch, length) in choices:
                raise ValueError(f"Invalid or duplicate split policy row: {row}")
            choices[batch, length] = splits
        return cls(choices)

    def lookup(self, lengths: Sequence[int]) -> int | None:
        """Use host lengths including the current token. Never extrapolate."""
        if not lengths or any(n != lengths[0] for n in lengths):
            return None
        return self.choices.get((len(lengths), lengths[0]))

    def select(self, lengths: Sequence[int], fallback: int = 1) -> int:
        return self.lookup(lengths) or fallback
