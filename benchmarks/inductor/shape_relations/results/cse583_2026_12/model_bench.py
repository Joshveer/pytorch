"""Small causal language model, FP32 inference, deterministic synthetic tokens.

Run each compiler in a fresh process and cache directory, for example:
    python model_bench.py cuda b5a0aeeb 1 > model-team.jsonl
The two models share the same initialization. One adds the team's XSA
projection after attention. Only sequence length varies; learned widths and
head count stay fixed as they would for a deployed model.
"""
import json
import re
import statistics
import sys
import time
import traceback
from unittest.mock import patch

if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("cuda", "mps"):
        sys.exit("usage: model_bench.py {mps|cuda} {c7963399|b5a0aeeb} REPEAT")
    # The evaluation harness installs its compiler import hook before torch.
    import evaluate as ev

import torch
from torch import nn
from torch.nn import functional as F
from workloads import xsa_unsqueeze

WIDTH = 256
HEADS = 8
VOCAB = 4096
DEPTH = 2
BATCH = 2
LENGTHS = (128, 64, 256, 128)
TOLERANCE = 2e-4


class DecoderBlock(nn.Module):
    def __init__(self, use_xsa):
        super().__init__()
        self.use_xsa = use_xsa
        self.pre_attention = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.project = nn.Linear(WIDTH, WIDTH)
        self.mlp = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, 4 * WIDTH),
            nn.GELU(),
            nn.Linear(4 * WIDTH, WIDTH),
        )

    def forward(self, x):
        batch, length, _ = x.shape
        qkv = self.qkv(self.pre_attention(x))
        query, key, value = qkv.view(batch, length, 3, HEADS, WIDTH // HEADS).unbind(2)
        attended = F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
            is_causal=True,
        ).transpose(1, 2)
        if self.use_xsa:
            attended = xsa_unsqueeze(attended, value)[0]
        x = x + self.project(attended.reshape(batch, length, WIDTH))
        return x + self.mlp(x)


class LanguageModel(nn.Module):
    def __init__(self, use_xsa):
        super().__init__()
        self.token = nn.Embedding(VOCAB, WIDTH)
        self.position = nn.Embedding(max(LENGTHS), WIDTH)
        self.layers = nn.Sequential(*(DecoderBlock(use_xsa) for _ in range(DEPTH)))
        self.norm = nn.LayerNorm(WIDTH)
        self.readout = nn.Linear(WIDTH, VOCAB, bias=False)

    def forward(self, tokens):
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        hidden = self.token(tokens) + self.position(positions)
        return self.readout(self.norm(self.layers(hidden)))


def timed_blocks(model, batches, sync):
    samples = []
    for _ in range(11):
        sync()
        start = time.perf_counter()
        for _ in range(3):
            for tokens in batches:
                model(tokens)
        sync()
        samples.append((time.perf_counter() - start) * 1e6 / (3 * len(batches)))
    return samples


@torch.no_grad()
def benchmark(model, batches, dynamic):
    torch._dynamo.reset()
    inputs = [tokens.clone() for tokens in batches]
    if dynamic:
        for tokens in inputs:
            torch._dynamo.mark_dynamic(tokens, 1)
    expected = [model(tokens) for tokens in inputs]
    graphs = []
    sources = []

    def backend(gm, example_inputs):
        graphs.append(1)
        return torch._inductor.compile(gm, example_inputs)

    transitions = []
    with (
        ev.config.patch({"triton.cudagraphs": False}),
        patch.object(ev.GraphLowering, "save_output_code", sources.append),
    ):
        ev.sync()
        start = time.perf_counter()
        compiled = torch.compile(model, backend=backend, fullgraph=True,
                                 dynamic=None if dynamic else False)
        for tokens, reference in zip(inputs, expected, strict=True):
            result = compiled(tokens)
            ev.sync()
            seconds = time.perf_counter() - start
            check = ev.check((result,), (reference,), TOLERANCE)[0]
            transitions.append(dict(length=tokens.shape[1], elapsed_s=seconds,
                                    graphs=len(graphs), failures=check[0], max_abs=check[1]))
            ev.sync()
            start = time.perf_counter()

        for _ in range(3):
            for tokens in inputs:
                compiled(tokens)
        warm_graphs = len(graphs)
        fixed = timed_blocks(compiled, [inputs[0]] * len(inputs), ev.sync)
        mixed = timed_blocks(compiled, inputs, ev.sync)
        assert len(graphs) == warm_graphs, "recompiled during warm timing"

    return dict(
        correct=all(row["failures"] == 0 for row in transitions),
        transitions=transitions, first_s=transitions[0]["elapsed_s"], graphs=len(graphs),
        kernels=[len(re.findall(r"(?m)^\w+\s*=\s*async_compile\.(?:metal|triton)\(", src))
                 for src in sources],
        fixed_us=statistics.median(fixed), mixed_us=statistics.median(mixed),
        fixed_samples=fixed, mixed_samples=mixed, tolerance=TOLERANCE,
    )


if __name__ == "__main__":
    for use_xsa in (False, True):
        torch.manual_seed(583)
        model = LanguageModel(use_xsa).eval().to(ev.device)
        tokens = [torch.randint(VOCAB, (BATCH, length)).to(ev.device) for length in LENGTHS]
        for dynamic in (True, False):
            record = dict(
                name="decoder-xsa" if use_xsa else "decoder", dynamic=dynamic,
                device=ev.device, revision=ev.revision, repeat=ev.repeat,
                native=torch.version.git_version, lengths=LENGTHS, batch=BATCH, depth=DEPTH,
                heads=HEADS, width=WIDTH, vocab=VOCAB, dtype="float32",
                parameters=sum(p.numel() for p in model.parameters()),
            )
            try:
                record.update(benchmark(model, tokens, dynamic))
            except Exception as exc:
                traceback.print_exc()
                record.update(error=str(exc)[:600], correct=False)
            record["loaded"] = sorted(ev.loaded)
            print(json.dumps(record), flush=True)
