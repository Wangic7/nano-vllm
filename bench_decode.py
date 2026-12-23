"""Time the Qwen3 decode data path from projected QKV to attention output.

Default: original torch.compile + FlashAttention against CUDA, Triton and both.
On an SM75 laptop run with --dtype fp16 --attention-impl sdpa. This is a
different, explicit reference. Use --modes both to require neither library.
"""

import argparse
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import random
from statistics import median

import torch

from nanovllm.kernels.dispatch import BACKENDS, NORM_MODES, SPLITS
from nanovllm.kernels.reference import reference_decode, reference_qkv
from nanovllm.layers.attention import store_kvcache
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.rotary_embedding import RotaryEmbedding


@dataclass
class Case:
    qkv: torch.Tensor
    positions: torch.Tensor
    q_weight: torch.Tensor
    k_weight: torch.Tensor
    rope: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    slots: torch.Tensor
    lengths: torch.Tensor
    pages: torch.Tensor
    eps: float = 1e-6

    def project_args(self):
        return (self.qkv, self.positions, self.q_weight, self.k_weight, self.rope,
                self.k_cache, self.v_cache, self.slots, self.eps)

    @classmethod
    def synthetic(cls, batch, length, dtype, seed):
        rng = torch.Generator(device="cuda").manual_seed(seed)
        def rand(*shape):
            return torch.randn(shape, device="cuda", dtype=dtype, generator=rng)

        count = batch * ((length + 255) // 256)
        pages = torch.randperm(count, device="cuda", dtype=torch.int32, generator=rng).view(batch, -1)
        lengths = torch.full((batch,), length, device="cuda", dtype=torch.int32)
        positions = lengths.long() - 1
        slots = pages[:, -1] * 256 + (length - 1) % 256
        rope = RotaryEmbedding(128, 128, length, 1_000_000).cos_sin_cache.cuda()
        return cls(rand(batch, 4096), positions, rand(128), rand(128), rope,
                   rand(count, 256, 8, 128), rand(count, 256, 8, 128), slots, lengths, pages)

    @classmethod
    def load(cls, path):
        # Only snapshots captured by capture_decode.py with compact active pages.
        data = torch.load(path, map_location="cuda", weights_only=True)
        case = cls(**data)
        b = case.qkv.size(0)
        lengths = case.lengths.long()
        if (lengths.shape != (b,) or case.pages.ndim != 2 or case.pages.size(0) != b
                or case.pages.dtype != torch.int32 or case.lengths.dtype != torch.int32
                or case.positions.shape != (b,) or case.slots.shape != (b,)
                or case.slots.dtype != torch.int32 or case.k_cache.shape != case.v_cache.shape
                or case.k_cache.shape[1:] != (256, 8, 128) or case.qkv.shape != (b, 4096)
                or case.qkv.dtype not in (torch.float16, torch.bfloat16)
                or case.k_cache.dtype != case.qkv.dtype or case.v_cache.dtype != case.qkv.dtype
                or not case.k_cache.is_contiguous() or not case.v_cache.is_contiguous()
                or not case.slots.is_contiguous() or not case.pages.is_contiguous()
                or not (lengths > 0).all() or not (lengths <= 256 * case.pages.size(1)).all()
                or not torch.equal(case.positions, lengths - 1)):
            raise ValueError("Invalid Qwen3-0.6B snapshot shape or lengths")
        active = torch.arange(case.pages.size(1), device="cuda")[None, :] * 256 < lengths[:, None]
        ids = case.pages[active]
        row = torch.arange(b, device="cuda")
        offsets = case.pages[row, (lengths - 1) // 256].long() * 256 + (lengths - 1) % 256
        if ((ids < 0).any() or (ids >= case.k_cache.size(0)).any()
                or not torch.equal(offsets, case.slots.long()) or offsets.unique().numel() != b):
            raise ValueError("Invalid active page or write slot")
        return case

    def reference(self):
        q, k, v = reference_qkv(self.qkv, self.positions, self.q_weight, self.k_weight,
                                self.rope, self.k_cache.size(2), self.eps)
        # All implementations replace the same active slots. Save only those
        # rows, not a second copy of the entire cache.
        self.store(k, v)
        o = reference_decode(q, self.k_cache, self.v_cache, self.lengths, self.pages, 128 ** -0.5)
        return q, k, v, o

    def store(self, k, v):
        for cache, values in ((self.k_cache, k), (self.v_cache, v)):
            cache.flatten(0, 1).index_copy_(0, self.slots.long(), values)


def flashinfer_pages(lengths, pages):
    """Padded block tables -> FlashInfer int32 CSR, preserving logical order."""
    counts = (lengths - 1) // 256 + 1
    indptr = torch.cat((counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)))
    active = torch.arange(pages.shape[1], device=pages.device)[None, :] < counts[:, None]
    return indptr, pages[active], (lengths - 1) % 256 + 1


def plan_flashinfer(case):
    from flashinfer import BatchDecodeWithPagedKVCacheWrapper

    # plan() and page conversion are per batch, reusable across model layers.
    workspace = torch.empty(128 * 2**20, dtype=torch.uint8, device=case.qkv.device)
    wrapper = BatchDecodeWithPagedKVCacheWrapper(workspace, "NHD", use_tensor_cores=False)
    wrapper.plan(*flashinfer_pages(case.lengths, case.pages), 16, 8, 128, 256,
                 q_data_type=case.qkv.dtype, kv_data_type=case.qkv.dtype, sm_scale=128 ** -0.5)
    return lambda q: wrapper.run(q.contiguous(), (case.k_cache, case.v_cache))


def build_functions(case, impl, norm_mode="eager"):
    from nanovllm.kernels.fused_qkv import fused_qkv
    from nanovllm.kernels.paged_decode import paged_decode

    q_norm, k_norm = RMSNorm(128, case.eps), RMSNorm(128, case.eps)
    q_norm.weight = torch.nn.Parameter(case.q_weight, requires_grad=False)
    k_norm.weight = torch.nn.Parameter(case.k_weight, requires_grad=False)
    rot = RotaryEmbedding(128, 128, 1, 1_000_000)
    rot.cos_sin_cache = case.rope
    cache_args = (case.k_cache, case.v_cache, case.lengths, case.pages, 128 ** -0.5)
    fused_args = case.project_args()

    def original():
        q, k, v = case.qkv.view(len(case.qkv), 32, 128).split([16, 8, 8], dim=1)
        q, k = rot(case.positions, q_norm(q), k_norm(k))
        store_kvcache(k, v, case.k_cache, case.v_cache, case.slots)
        return q

    def fused():
        return fused_qkv(*fused_args, norm_mode=norm_mode)

    def attention(q):
        if impl == "sdpa":
            from nanovllm.layers.sdpa import sdpa_decode
            return sdpa_decode(q, *cache_args)
        from flash_attn import flash_attn_with_kvcache
        return flash_attn_with_kvcache(
            q.unsqueeze(1), case.k_cache, case.v_cache,
            cache_seqlens=case.lengths, block_table=case.pages,
            softmax_scale=128 ** -0.5, causal=True,
        ).squeeze(1)

    def choose(mode, splits, q_per_cta):
        if mode == "flashinfer":
            return fused, plan_flashinfer(case)
        pre = fused if mode in ("triton", "both") else original
        def cuda(q):
            return paged_decode(q.contiguous(), *cache_args, splits=splits, q_per_cta=q_per_cta)
        return pre, cuda if mode in ("cuda", "both") else attention
    return choose


def check(case, expected, pre, attend):
    # Poison active writes so an earlier successful backend cannot mask missing writes.
    for cache in (case.k_cache, case.v_cache):
        cache.flatten(0, 1).index_fill_(0, case.slots.long(), float("nan"))
    q = pre()
    actual = (q, case.k_cache.flatten(0, 1)[case.slots.long()],
              case.v_cache.flatten(0, 1)[case.slots.long()], attend(q))
    errors = {}
    for label, x, y in zip(("q", "k", "v", "attention"), actual, expected, strict=True):
        tol = 0.005 if case.qkv.dtype == torch.float16 else 0.04
        if label == "v":
            tol = 0
        torch.testing.assert_close(x.float(), y.float(), atol=tol, rtol=tol)
        errors[label] = (x.float() - y.float()).abs().max().item()
    return q, errors


def timed(fn, iters):
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1000 / iters


def run_case(case, args, rng):
    expected = case.reference()
    choose = build_functions(case, args.attention_impl, args.norm_mode)
    shape = {"batch": len(case.qkv), "context_min": int(case.lengths.min()),
             "context_max": int(case.lengths.max()), "dtype": str(case.qkv.dtype)}
    methods = {}
    records = {}
    for mode in args.modes:
        variants = [(s, h) for s in args.splits for h in args.q_per_cta] if mode in ("cuda", "both") else [(1, 1)]
        for splits, heads in variants:
            pre, attend = choose(mode, splits, heads)
            q, errors = check(case, expected, pre, attend)
            key = mode, splits, heads
            methods[key] = {
                "prepare": pre,
                "attention": lambda att=attend, x=q: att(x),
                "combined": lambda att=attend, p=pre: att(p()),
            }
            records[key] = dict(**shape, mode=mode, splits=splits, q_per_cta=heads, max_abs_error=errors,
                                rounds_us={name: [] for name in methods[key]})
            for _ in range(args.warmup):
                methods[key]["combined"]()
    torch.cuda.synchronize()
    keys = list(methods)
    for _ in range(args.rounds):
        rng.shuffle(keys)
        for key in keys:
            for stage, fn in methods[key].items():
                records[key]["rounds_us"][stage].append(timed(fn, args.iters))
    for r in records.values():
        r["median_us"] = {stage: median(values) for stage, values in r["rounds_us"].items()}
        print(f"batch={r['batch']:>2} len={r['context_max']:>4} {r['mode']:>8} "
              f"splits={r['splits']} q/cta={r['q_per_cta']} attn={r['median_us']['attention']:.2f} combined={r['median_us']['combined']:.2f} us", flush=True)
    return list(records.values())

@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16, 32])
    parser.add_argument("--lengths", type=int, nargs="+", default=[256, 1024, 2048, 4096])
    parser.add_argument("--splits", type=int, nargs="+", choices=SPLITS, default=[1])
    parser.add_argument("--q-per-cta", type=int, nargs="+", choices=(1, 2), default=[1],
                        help="Query heads per CUDA block. Use 1 2 for an interleaved comparison.")
    parser.add_argument("--norm-mode", choices=NORM_MODES, default="eager",
                        help="RMSNorm rounding for fused preprocessing only")
    parser.add_argument("--modes", nargs="+", choices=(*BACKENDS, "flashinfer"), default=list(BACKENDS))
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="bf16")
    parser.add_argument("--attention-impl", choices=("flash", "sdpa"), default="flash")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, help="Instead of synthetic inputs, replay one saved layer")
    args = parser.parse_args()
    if args.norm_mode != "eager" and not {"triton", "both", "flashinfer"}.intersection(args.modes):
        parser.error("Alternate RMSNorm rounding requires a fused path")
    if 2 in args.q_per_cta and not {"cuda", "both"}.intersection(args.modes):
        parser.error("Two query heads per block require CUDA attention")
    if min(args.iters, args.warmup, args.rounds, *args.batches, *args.lengths) < 1:
        parser.error("All dimensions, warmup, iters and rounds must be positive")
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required")
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    if not args.snapshot and dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        parser.error("Use --dtype fp16 on SM75")
    report = {
        "settings": {k: v for k, v in vars(args).items() if k != "output"},
        "scope": "projected QKV through decode attention, CUDA event mean us/iteration per round",
        "device": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
        "torch": torch.__version__, "triton": version("triton"),
        "results": [],
    }
    if args.attention_impl == "flash" and any(m in ("baseline", "triton") for m in args.modes):
        report["flash_attn"] = version("flash-attn")
    if "flashinfer" in args.modes:
        report["flashinfer"] = version("flashinfer-python")
        report["flashinfer_scope"] = "NHD, use_tensor_cores=False. CSR construction and plan excluded."
    rng = random.Random(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.snapshot:
        cases = [Case.load(args.snapshot)]
        report["settings"]["dtype"] = str(cases[0].qkv.dtype)
        for option in ("lengths", "batches"):
            del report["settings"][option]
    else:
        cases = (Case.synthetic(b, n, dtype, args.seed) for b in args.batches for n in args.lengths)
    for case in cases:
        report["results"].extend(run_case(case, args, rng))
        del case
        args.output.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
