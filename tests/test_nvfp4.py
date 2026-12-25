"""Unit tests for the Qwen-Image 2.1 path: native NVFP4, FP8 and BF16 checkpoints (cz_nvfp4 +
its branches in cz_pipeline).

Only tiny models are built, on the CPU. Only the NVFP4 layer test touches the GPU, and it is skipped without one
(CUDA_VISIBLE_DEVICES=-1 hides the card; an empty value does not survive on Windows) or outside the NVFP4 venv.

Run:  .venv/Scripts/python tests/test_nvfp4.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cz_nvfp4 as N  # noqa: E402
import cz_pipeline as P  # noqa: E402


def test_header_detection():
    nvfp4 = {"a.weight": {"dtype": "U8"}, "a.weight_scale": {"dtype": "F8_E4M3"},
             "a.weight_scale_2": {"dtype": "F32"}, "__metadata__": {"format": "pt"}}
    fp8 = {"a.weight": {"dtype": "F8_E4M3"}, "a.weight_scale": {"dtype": "F32"}}
    assert N.header_is_nvfp4(nvfp4)
    assert not N.header_is_nvfp4(fp8)
    assert not N.header_is_nvfp4({})


def test_expected_keys_split_the_fused_gate():
    keys = {"transformer_blocks.0.img_mlp.gate_up.weight",
            "transformer_blocks.0.img_mlp.gate_up.weight_scale",
            "transformer_blocks.0.img_mlp.gate_up.weight_scale_2",
            "transformer_blocks.0.img_mlp.gate_up.comfy_quant",
            "transformer_blocks.0.img_mlp.out.weight"}
    assert N.expected_keys(keys) == {"transformer_blocks.0.img_mlp.gate_layer.weight",
                                     "transformer_blocks.0.img_mlp.proj.weight",
                                     "transformer_blocks.0.img_mlp.out.weight"}


def test_encoder_keys():
    assert N.encoder_key("model.layers.3.mlp.up_proj.weight") == "model.language_model.layers.3.mlp.up_proj.weight"
    assert N.encoder_key("model.embed_tokens.weight") == "model.language_model.embed_tokens.weight"
    assert N.encoder_key("model.norm.weight") == "model.language_model.norm.weight"
    assert N.encoder_key("model.visual.blocks.0.norm1.weight") == "model.visual.blocks.0.norm1.weight"
    assert N.encoder_key("lm_head.weight") == "lm_head.weight"


class FakePipe:
    _cz_q21_path = "x.safetensors"

    def __init__(self):
        self.kw = None

    def __call__(self, **kw):
        self.kw = kw
        return "out"


def test_call_forces_the_turbo_settings():
    pipe = FakePipe()
    out = P._qwen_call(pipe, prompt="a cat", true_cfg_scale=4.0, negative_prompt="ugly",
                       callback_on_step_end=print,
                       callback_on_step_end_tensor_inputs=["latents"])
    assert out == "out"
    assert pipe.kw == {"prompt": "a cat", "true_cfg_scale": 1.0, "negative_prompt": None}


def test_edit_loras_are_refused_not_dropped():
    saved = P.EDIT_LORAS, P.EDIT_LORAS_ENABLED, P.EDIT_SPEED
    P.EDIT_LORAS, P.EDIT_LORAS_ENABLED, P.EDIT_SPEED = [("a.safetensors", 1.0)], True, None
    try:
        P._apply_edit_loras(FakePipe())
    except RuntimeError as e:
        assert "Qwen-Image 2.1" in str(e) and "a.safetensors" in str(e)
        assert "Edit speed" not in str(e)               # only what is really on
    else:
        raise AssertionError("an edit without its LoRA would be a false result")
    finally:
        P.EDIT_LORAS, P.EDIT_LORAS_ENABLED, P.EDIT_SPEED = saved


def test_a_page_reload_shows_the_edit_lora_still_active():
    import cz_edit_loras as E
    import cz_ui as U
    saved = P.EDIT_LORAS, P.EDIT_SPEED, E.resolve
    name = E.names()[0]

    def resolve(n, download=True, progress=None):
        if n != name:
            raise FileNotFoundError(n)
        return "D:/loras/active.safetensors"
    try:
        E.resolve = resolve
        P.EDIT_LORAS, P.EDIT_SPEED = [("D:/loras/active.safetensors", 0.8)], {"name": "Auto", "path": None}
        dd, w, status, speed = U._ui_edit_sync()
        assert E.strip_label(dd["value"]) == name
        assert dd["value"] in [c[0] if isinstance(c, (tuple, list)) else c for c in dd["choices"]]
        assert w["value"] == 0.8 and name in status and speed["value"] == "Auto"
        P.EDIT_LORAS, P.EDIT_SPEED = [], None
        dd, w, status, speed = U._ui_edit_sync()
        assert dd["value"] == "None" and status == "" and speed["value"] == "Off"
    finally:
        P.EDIT_LORAS, P.EDIT_SPEED, E.resolve = saved


def test_encoder_only_visits_the_device_while_encoding():
    moves = []

    class Encoder:
        def to(self, device):
            moves.append(device)

    class Pipe:
        text_encoder = Encoder()

        def encode_prompt(self, prompt, image=None):
            moves.append(f"encode {prompt}")
            if prompt == "boom":
                raise ValueError(prompt)
            return (prompt, None)

    pipe = Pipe()
    N.encoder_on_demand(pipe, "gpu")
    assert moves == ["cpu"]
    assert pipe.encode_prompt("a") == ("a", None)
    assert moves == ["cpu", "gpu", "encode a", "cpu"]
    moves.clear()
    assert pipe.encode_prompt(prompt="a") == ("a", None)
    assert moves == []                               # remembered: the encoder stays in RAM
    pipe.encode_prompt("a", image="photo")
    pipe.encode_prompt("a", image="photo")
    assert moves.count("encode a") == 2              # an edit reads its image: never remembered
    moves.clear()
    for i in range(N._PROMPT_MEMO_MAX + 1):
        pipe.encode_prompt(f"p{i}")
    moves.clear()
    pipe.encode_prompt("p0")
    assert moves == ["gpu", "encode p0", "cpu"]      # bounded: the oldest one left
    moves.clear()
    try:
        pipe.encode_prompt("boom")
    except ValueError:
        pass
    assert moves == ["gpu", "encode boom", "cpu"]    # a failure must not strand it in VRAM


def test_edit_list_offers_an_nvfp4_file_whatever_its_name():
    import json
    import struct
    import tempfile
    d = tempfile.mkdtemp()

    def write(name, header):
        raw = json.dumps(header).encode()
        with open(os.path.join(d, name), "wb") as f:
            f.write(struct.pack("<Q", len(raw)) + raw)

    dit = {"txt_in.in_layer.weight": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 0]},
           "transformer_blocks.0.attn.to_q.weight": {"dtype": "U8", "shape": [4, 2], "data_offsets": [0, 0]},
           "transformer_blocks.0.attn.to_q.weight_scale_2": {"dtype": "F32", "shape": [], "data_offsets": [0, 0]}}
    write("qwen_image_2.1_turbo_nvfp4.safetensors", dit)
    write("plain_model.safetensors",
          {"transformer_blocks.0.attn.to_q.weight": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 0]}})
    saved = P._checkpoint_dirs
    P._checkpoint_dirs = lambda: [d]
    try:
        names = [os.path.basename(p) for p in P.list_edit_models()]
    finally:
        P._checkpoint_dirs = saved
    assert names == ["qwen_image_2.1_turbo_nvfp4.safetensors"]


def test_edit_model_follows_an_nvfp4_checkpoint():
    import types
    saved = (P.ZIMAGE_TRANSFORMER, P.OMNI_MODEL, P._DERIVED, P._OMNI_REPO,
             P._is_q21_path, P._load_omni)
    loads = []

    def fake_load():
        P._OMNI_REPO = P._omni_repo()
        loads.append(P._OMNI_REPO)
        P._DERIVED["omni"] = types.SimpleNamespace(repo=P._OMNI_REPO)
        return P._DERIVED["omni"]

    P._is_q21_path = lambda p: bool(p) and str(p).endswith("nvfp4.safetensors")
    P._load_omni = fake_load
    try:
        P.OMNI_MODEL, P._DERIVED, P._OMNI_REPO = "edit2511.gguf", {}, None
        P.ZIMAGE_TRANSFORMER = "qwen-image-Q4_K_M.gguf"
        assert P.get_pipe("omni").repo == "edit2511.gguf"     # the Edit setting
        P.ZIMAGE_TRANSFORMER = "x_nvfp4.safetensors"
        assert P.get_pipe("omni").repo == "x_nvfp4.safetensors"  # follows the checkpoint
        assert P.get_pipe("omni").repo == "x_nvfp4.safetensors"  # ... and is reused
        P.ZIMAGE_TRANSFORMER = "qwen-image-Q4_K_M.gguf"
        assert P.get_pipe("omni").repo == "edit2511.gguf"     # back to the Edit setting
        assert loads == ["edit2511.gguf", "x_nvfp4.safetensors", "edit2511.gguf"]
    finally:
        (P.ZIMAGE_TRANSFORMER, P.OMNI_MODEL, P._DERIVED, P._OMNI_REPO,
         P._is_q21_path, P._load_omni) = saved


def test_qwen21_headers_whatever_their_format():
    w = lambda d: {"dtype": d, "shape": [4, 4], "data_offsets": [0, 0]}
    q21 = {"txt_in.in_layer.weight": w("F8_E4M3"), "img_in.weight": w("F8_E4M3")}
    assert N.header_is_qwen21(q21) and N.header_format(q21) == "FP8"
    assert N.header_format({**q21, "img_in.weight": w("BF16"), "txt_in.in_layer.weight": w("BF16")}) == "BF16"
    int8 = {"txt_in.in_layer.weight": w("I8"), "txt_in.in_layer.weight_scale": w("F32")}
    assert N.header_format(int8) == "INT8" and N.header_problem(int8) is None
    assert "INT8" in N.header_problem({"txt_in.in_layer.weight": w("I8")})       # no scale
    assert N.header_problem(q21) is None
    assert not N.header_is_qwen21({"txt_in.weight": w("BF16"), "img_in.weight": w("BF16")})  # 2512


def test_turbo_or_full_schedule():
    assert N.is_turbo({}) and N.is_turbo({"steps": 8, "guidance": 1.0}) and N.is_turbo({"steps": None})
    assert not N.is_turbo({"steps": 25, "guidance": 1.0})        # FinalCut: a grid at 8 steps
    assert not N.is_turbo({}, "noct_q_v4_base_nvfp4.safetensors")
    assert N.is_turbo({}, "x_base_turbo.safetensors") and N.is_turbo({}, "database_v2.safetensors")
    assert not N.is_turbo({"steps": "40", "guidance": 3.0})      # fwaunTune


def test_run_bat_gets_the_venv_of_the_last_model():
    import tempfile
    d = tempfile.mkdtemp()
    mark = os.path.join(d, "cache", "last_model_q21")
    N.remember_venv(False, d)
    assert not os.path.exists(mark)
    N.remember_venv(True, d)
    N.remember_venv(True, d)
    assert os.path.exists(mark)
    N.remember_venv(False, d)
    assert not os.path.exists(mark)
    with open(os.path.join(os.path.dirname(N.__file__), "run.bat"), encoding="utf-8") as f:
        assert "cache\\last_model_q21" in f.read()


def test_q21_call_follows_the_schedule():
    import cz_pipeline as P
    seen = {}

    class Pipe:
        _cz_q21_path = "x.safetensors"
        _cz_q21_turbo = True

        def __call__(self, **kw):
            seen.clear()
            seen.update(kw)
    pipe = Pipe()
    kw = dict(prompt="a", num_inference_steps=40, true_cfg_scale=3.0, negative_prompt=None)
    P._qwen_call(pipe, **kw)
    assert seen["true_cfg_scale"] == 1.0 and seen["negative_prompt"] is None
    pipe._cz_q21_turbo = False
    P._qwen_call(pipe, **kw)
    assert seen["true_cfg_scale"] == 3.0 and seen["negative_prompt"] == " "


def test_edit_never_reuses_the_noise_of_its_reference():
    import types
    from PIL import Image
    q21 = types.SimpleNamespace(_cz_q21_path="x.safetensors")
    a, b = Image.new("RGB", (32, 32), "red"), Image.new("RGB", (32, 32), "blue")
    s = P._edit_seed(q21, 42, [a])
    assert s != 42 and 0 <= s < 2 ** 63
    assert s == P._edit_seed(q21, 42, [a.copy()])            # reproducible
    others = [P._edit_seed(q21, 43, [a]), P._edit_seed(q21, 42, [b]),    # an edit of an edit
              P._edit_seed(q21, 42, [a, b]), P._edit_seed(q21, 42, [b, a])]
    assert len({s, *others}) == 5
    assert P._edit_seed(q21, -1, [a]) == -1                  # random stays random
    assert P._edit_seed(types.SimpleNamespace(), 42, [a]) == 42          # 2509 / 2511


def test_generate_omni_uses_the_edit_seed():
    from PIL import Image
    pipe = FakePipe()
    saved = (P.get_pipe, P._apply_edit_loras, P._set_slicing, P._make_generator)
    P.get_pipe, P._apply_edit_loras = (lambda kind: pipe), (lambda p: None)
    P._set_slicing, P._make_generator = (lambda *a: None), (lambda seed: seed)
    img = Image.new("RGB", (32, 32), "red")
    pipe.__class__ = type("Pipe", (FakePipe,), {"__call__": lambda self, **kw: (
        setattr(self, "kw", kw), type("Out", (), {"images": [img]})())[1]})
    try:
        P.generate_omni([img], "make it blue", "", 32, 32, 8, 42)
    finally:
        P.get_pipe, P._apply_edit_loras, P._set_slicing, P._make_generator = saved
    assert pipe.kw["generator"] == P._edit_seed(pipe, 42, [img]) != 42


def test_to_fp8_round_trip():
    import torch
    t = torch.randn(64, 32) * 3
    q, scale = N.to_fp8(t)
    assert q.dtype == torch.float8_e4m3fn and scale.ndim == 0
    back = q.float() * scale
    assert (back - t).abs().max() <= t.abs().max() * 0.07      # 3 mantissa bits


TINY = {"_class_name": "QwenImage21Transformer2DModel", "num_layers": 1, "attention_head_dim": 8,
        "num_attention_heads": 2, "context_in_dim": 16, "in_channels": 4, "out_channels": 4,
        "axes_dims_rope": [2, 3, 3]}


def _tiny_checkpoint(fmt, d):
    """A random tiny 2.1 transformer written in one of the layouts met on Civitai/HF, plus its
    reference weights (what the file means once widened to float32)."""
    import json
    import torch
    from diffusers import QwenImage21Transformer2DModel as Model
    from safetensors.torch import save_file
    os.makedirs(os.path.join(d, "transformer"), exist_ok=True)
    with open(os.path.join(d, "transformer", "config.json"), "w") as f:
        json.dump(TINY, f)
    torch.manual_seed(0)
    model = Model.from_config(Model.load_config(d, subfolder="transformer"))
    linears = {n + ".weight" for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    ref, out = {}, {}
    for k, t in model.state_dict().items():
        t = t.float() + (0.5 if "norm" in k else 0)              # norms are not all ones
        if fmt == "fp8_raw" or (fmt == "fp8_scaled" and k in linears):
            scale = t.abs().amax() / 448 if fmt == "fp8_scaled" else torch.tensor(1.0)
            q = (t / scale).to(torch.float8_e4m3fn)
            ref[k] = q.float() * scale
            out[k] = q
            if fmt == "fp8_scaled":
                out[k[:-len("weight")] + "weight_scale"] = scale.float()
                out[k[:-len("weight")] + "comfy_quant"] = torch.tensor(list(b'{"format":"float8_e4m3fn"}'), dtype=torch.uint8)
        elif fmt == "int8_convrot" and k in linears and ".attn." in k:
            rot = (t.unflatten(-1, (-1, 4)) @ N.hadamard(4)).flatten(-2)   # as ComfyUI writes it
            scale = rot.abs().amax(1, keepdim=True) / 127
            ref[k] = t
            out[k] = (rot / scale).round().to(torch.int8)
            out[k + "_scale"] = scale
            blob = b'{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 4}'
            out[k[:-len("weight")] + "comfy_quant"] = torch.tensor(list(blob), dtype=torch.uint8)
            out["transformer_blocks.0.attn.comfy_attention.config"] = torch.zeros(4, dtype=torch.uint8)
        else:
            ref[k] = t.to(torch.bfloat16).float()
            out[k] = t.to(torch.bfloat16)
    if fmt != "fp8_scaled":                                       # ComfyUI fuses gate + up
        for k in [k for k in out if k.endswith("img_mlp.gate_layer.weight")]:
            up = k.replace("gate_layer", "proj")
            out[k.replace("gate_layer", "gate_up")] = torch.cat([out.pop(k), out.pop(up)])
    path = os.path.join(d, fmt + ".safetensors")
    save_file(out, path)
    return path, ref


def test_loads_every_qwen21_layout_on_the_cpu():
    try:
        import diffusers
        if not hasattr(diffusers, "QwenImage21Transformer2DModel"):
            raise ImportError
    except ImportError:
        print("  skipped (needs the Qwen-Image 2.1 venv: .venv-nvfp4)")
        return
    import tempfile
    import torch
    import torch.nn.functional as F
    for fmt in ("fp8_raw", "fp8_scaled", "bf16", "int8_convrot"):
        d = tempfile.mkdtemp()
        path, ref = _tiny_checkpoint(fmt, d)
        model = N.load_transformer(path, d, torch.bfloat16, "cpu")
        assert not [n for n, p in model.named_parameters() if p.is_meta], fmt
        torch.manual_seed(1)
        x = torch.randn(3, 16, dtype=torch.bfloat16)
        blk = model.transformer_blocks[0]
        for name in ("attn.to_q", "attn.to_out.0"):
            got = blk.get_submodule(name)(x).float()
            want = x.float() @ ref[f"transformer_blocks.0.{name}.weight"].T
            assert F.cosine_similarity(got.flatten(), want.flatten(), dim=0) > 0.99, (fmt, name)
        p = "transformer_blocks.0.img_mlp."
        gate = x.float() @ ref[p + "gate_layer.weight"].T
        up = x.float() @ ref[p + "proj.weight"].T
        want = (F.silu(gate) * up) @ ref[p + "out.weight"].T
        got = blk.img_mlp(x).float()
        assert F.cosine_similarity(got.flatten(), want.flatten(), dim=0) > 0.99, (fmt, "mlp")
        norm = "transformer_blocks.0.attn.norm_q.weight"
        assert torch.allclose(model.state_dict()[norm].float(), ref[norm], atol=1e-2), (fmt, "norm")


def test_regular_venv_gets_an_actionable_reason():
    problem = N.runtime_problem(check_device=False)
    assert problem is None or "nvfp4" in problem


def test_native_layer_matches_the_dequantized_one():
    if N.runtime_problem():
        print("  skipped (needs the NVFP4 venv and a Blackwell GPU: torch's CPU refuses this product)")
        return
    import torch
    import torch.nn.functional as F
    from comfy_kitchen.tensor import QuantizedTensor
    torch.manual_seed(0)
    w = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
    weight = QuantizedTensor.from_float(w, N.LAYOUT, scale=None)
    x = torch.randn(2, 3, 64, device="cuda", dtype=torch.bfloat16)
    out = N._layer_class()(weight).forward(x)
    ref = F.linear(x, weight.dequantize())
    assert out.shape == (2, 3, 32)
    assert F.cosine_similarity(out.flatten(), ref.flatten(), dim=0) > 0.95


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
