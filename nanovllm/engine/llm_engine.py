import atexit
from dataclasses import dataclass, fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.kernels.dispatch import DecodePlan
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


@dataclass
class StepResult:
    finished: list[tuple[int, list[int]]]
    tokens: dict[int, int]
    prefill_tokens: int
    decode_tokens: int
    decode_plan: DecodePlan = DecodePlan()


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)

    def exit(self):
        if not hasattr(self, "model_runner"):
            return
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)
        return seq.seq_id

    def step_with_events(self) -> StepResult:
        seqs = self.scheduler.schedule()
        prefill = sum(seq.num_scheduled_tokens for seq in seqs if seq.is_prefill)
        decode = sum(seq.num_scheduled_tokens for seq in seqs if not seq.is_prefill)
        sample_indices = [
            i for i, seq in enumerate(seqs)
            if seq.num_cached_tokens + seq.num_scheduled_tokens == len(seq)
        ]
        sparse_indices = sample_indices if len(sample_indices) < len(seqs) else None
        ids = self.model_runner.call("run", seqs, prefill > 0, sparse_indices)
        tokens = {seqs[i].seq_id: token for i, token in zip(sample_indices, ids, strict=True)}
        self.scheduler.postprocess(seqs, tokens)
        finished = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return StepResult(finished, tokens, prefill, decode, self.model_runner.last_decode)

    def step(self):
        result = self.step_with_events()
        return result.finished, result.prefill_tokens or -result.decode_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            result = self.step_with_events()
            elapsed = perf_counter() - t
            if result.prefill_tokens:
                prefill_throughput = result.prefill_tokens / elapsed
            if result.decode_tokens:
                decode_throughput = result.decode_tokens / elapsed
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in result.finished:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
