"""Separate driver resource estimates and graph-replayed merge microbenchmark."""
import argparse
import ctypes as ct
import json
from pathlib import Path
from statistics import median

import torch

from nanovllm.kernels.paged_decode import _check, _kernels, _launch


def resources(driver, function, threads, max_threads):
    def attribute(code):
        value = ct.c_int()
        _check(driver.cuFuncGetAttribute(ct.byref(value), code, function), "cuFuncGetAttribute")
        return value.value

    active = ct.c_int()
    _check(driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        ct.byref(active), function, threads, ct.c_size_t(0)), "cuOccupancyMaxActiveBlocksPerMultiprocessor")
    # CUfunction_attribute from cuda.h. The driver computes a limit, not achieved occupancy.
    return dict(threads=threads, regs_per_thread=attribute(4), static_shared_bytes=attribute(1),
                local_bytes_per_thread=attribute(3), max_blocks_per_sm=active.value,
                theoretical_occupancy=active.value * threads / max_threads)


def measure_merge(driver, merge, batch, splits, dtype, repeats=100):
    rows = batch * 16
    partial = torch.ones((rows, splits, 130), device="cuda")
    out = torch.empty((rows, 128), device="cuda", dtype=dtype)
    stream = torch.cuda.current_stream().cuda_stream

    def launch():
        _launch(driver, merge, rows, 1, 128, stream,
                ct.c_void_p(partial.data_ptr()), ct.c_void_p(out.data_ptr()), ct.c_int(splits))

    launch()
    torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(repeats):
            launch()
    graph.replay()
    samples = []
    for _ in range(5):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1000 / repeats)
    return dict(batch=batch, splits=splits, graph_nodes=repeats, rounds_us=samples, median_us=median(samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    torch.empty(1, device=device)  # Establish a current context before loading the CUBIN.
    driver, (single, pair), merge = _kernels(device, dtype)
    kernels = {name: resources(driver, func, threads, props.max_threads_per_multi_processor)
               for name, func, threads in (("paged_gqa", single, 256), ("paged_gqa_pair", pair, 256),
                                           ("merge_splits", merge, 128))}
    with torch.cuda.stream(torch.cuda.Stream()):
        probes = [measure_merge(driver, merge, batch, splits, dtype)
                  for batch in (1, 4, 16) for splits in (2, 4, 8)]
    report = dict(device=props.name, sms=props.multi_processor_count, torch=torch.__version__,
                  cuda=torch.version.cuda, dtype=str(dtype), kernels=kernels,
                  scope="isolated merge_splits on repeated all-one states under graph replay",
                  merge=probes)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(kernels)
    print([(row["batch"], row["splits"], round(row["median_us"], 2)) for row in probes])


if __name__ == "__main__":
    main()
