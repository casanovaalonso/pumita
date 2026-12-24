"""Exercise the same independent 256-token windows with and without layer streaming."""
import argparse
import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as q
from qwen_bf16_forward import forward_window
from qwen_bf16_reference import export_rows
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
device = parser.parse_args().device
cfg = q.Qwen4MoeTextConfig.from_pretrained("build/Qwen4-35B-A3B-BF16", local_files_only=True)
cfg._attn_implementation = cfg._experts_implementation = "eager"
cfg.num_hidden_layers = 2
cfg.layer_types = [cfg.layer_types[0], cfg.layer_types[3]]
assert cfg.layer_types == ["linear_attention", "indexed_attention"]
cfg.ple_layer_ids = []
cfg.num_experts, cfg.num_experts_per_tok, cfg.vocab_size = 4, 2, 128
torch.manual_seed(139)
with torch.inference_mode():
    model = q.Qwen4MoeTextModel(cfg).eval().to(device=device, dtype=torch.bfloat16)
    x = torch.randint(0,128,(2,256),device=device)
    expected = []
    def record(module, inputs, outputs):
        expected.append((inputs[0].clone(), outputs[2].clone()))
    handles = [layer.mlp.gate.register_forward_hook(record) for layer in model.layers]
    z = model(input_ids=x, use_cache=False).last_hidden_state
    for handle in handles:
        handle.remove()
    hidden = model.embed_tokens(x).repeat(1,1,cfg.hc_count)
    for i, layer in enumerate(model.layers):
        hidden, inputs, ids = forward_window(layer, cfg, model.rotary_emb, x, hidden)
        torch.testing.assert_close(inputs, expected[i][0], atol=0, rtol=0)
        torch.testing.assert_close(ids, expected[i][1], atol=0, rtol=0)
    torch.testing.assert_close(model.hyper_connection_mixer(hidden), z, atol=0, rtol=0)
    print("PASS exact router inputs, expert IDs and output on linear and full attention")
    head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, device=device, dtype=torch.bfloat16)
    with TemporaryDirectory() as temp:
        rows = Path(temp)/"rows.bin"
        export_rows(z.view(torch.uint16).cpu().numpy(), x.cpu().numpy(), head.weight, rows)
        got = np.fromfile(rows, dtype=[("pos", "<i8"), ("target", "<i4"), ("lp", "<f4", (128,))])
        np.testing.assert_array_equal(got["pos"], np.tile(np.arange(128,255), 2))
        np.testing.assert_array_equal(got["target"], x[:,129:].cpu().numpy().reshape(-1))
        expected_lp = head(z)[:,128:255].float().log_softmax(dim=-1).reshape(-1,128)
        np.testing.assert_allclose(got["lp"], expected_lp.cpu().numpy(), atol=1e-6, rtol=1e-6)
        print("PASS BF16 head and row positions against dense output")
