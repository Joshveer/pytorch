import evaluate as ev
import json
for label, fn, shapes in ev.cases():
    if label in ("control","groupnorm-silu","xsa_unsqueeze-fp32","xsa_expand-fp32","layernorm_split-large","softmax_split-large"):
        row = ev.run(label, fn, shapes, True)
        row.update(name=label, dynamic=True, revision=ev.revision, repeat=ev.repeat,
                   device=ev.device, native=ev.torch.version.git_version)
        print(json.dumps(row), flush=True)
