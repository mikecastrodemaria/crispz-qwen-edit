"""Qwen-Image 2.1 Turbo in NVFP4, run natively (Blackwell tensor cores, through comfy-kitchen).

The existing dequant loader turns FP8/INT8 into bf16 and pays the full memory footprint.
NVFP4 is worth having only when it is NOT dequantized: measured on an RTX 5090 at 1024x1024,
one transformer pass takes 0.28 s and 6.1 GB natively against 0.46 s and 14.0 GB in bf16.
So the transformer keeps its packed weights here. The text encoder is dequantized to bf16:
public ComfyUI runs it in full precision too.

Needs its own environment (requirements-nvfp4.txt): Python >= 3.11, torch cu130 or later,
transformers 5, a recent diffusers and comfy-kitchen. Every heavy import is lazy, so this
module imports fine in the regular venv and runtime_problem() says what is missing.
"""
import re
import types

DEFAULT_BASE_REPO = "Qwen/Qwen-Image-2.1-Turbo"
DEFAULT_ENCODER_REPO = "BennyDaBall/Qwen-Image-2.1-Turbo-NVFP4"
DEFAULT_ENCODER_FILE = "text_encoders/qwen3vl_8b_turbo_nvfp4.safetensors"
DEFAULT_TRANSFORMER_FILE = "diffusion_models/qwen_image_2.1_turbo_nvfp4.safetensors"

LAYOUT = "TensorCoreNVFP4Layout"
# comfy_attention.config: a hint on which attention kernel ComfyUI should use, no weights in it.
_QUANT_SUFFIXES = (".weight_scale", ".weight_scale_2", ".comfy_quant", ".comfy_attention.config")
_FUSED_GATE = "img_mlp.gate_up.weight"
_MIN_CUDA = (13,)
_MIN_SM_MAJOR = 10
_PROMPT_MEMO_MAX = 8
VENV_MARK = False           # remember_venv() writes only once the app is launched (cz_cli)
TURBO_MAX_STEPS = 12        # distilled checkpoints are advised at 4 to 10 steps


def header_is_nvfp4(hdr):
    """True when a safetensors header holds NVFP4 weights: packed U8 X.weight beside the
    per-tensor X.weight_scale_2 that only this format has."""
    for k, v in (hdr or {}).items():
        if k.endswith(".weight_scale_2") and isinstance(v, dict):
            w = hdr.get(k[:-len("_scale_2")])
            if isinstance(w, dict) and str(w.get("dtype", "")).upper() == "U8":
                return True
    return False


def header_is_qwen21(hdr):
    """True for a Qwen-Image 2.1 transformer, whatever its format: only 2.1 projects the text
    through txt_in.in_layer (Qwen-Image 1 / 2512 has a single txt_in)."""
    return any(k.endswith("txt_in.in_layer.weight") for k in (hdr or {}))


def header_format(hdr):
    """A short label of how a 2.1 checkpoint stores its linear weights, for the log."""
    if header_is_nvfp4(hdr):
        return "NVFP4"
    kinds = {str(v.get("dtype", "")).upper() for k, v in (hdr or {}).items()
             if isinstance(v, dict) and k.endswith(".weight")}
    if "I8" in kinds:
        return "INT8"
    if "F8_E4M3" in kinds:
        return "FP8"
    return "BF16" if "BF16" in kinds else ("/".join(sorted(kinds)) or "?")


def header_problem(hdr):
    """Why a 2.1 checkpoint cannot be loaded here (an actionable str), or None."""
    for k, v in (hdr or {}).items():
        if (isinstance(v, dict) and k.endswith(".weight") and k + "_scale" not in hdr
                and str(v.get("dtype", "")).upper() == "I8"):
            return (f"INT8 weights without their scale ({k}): this quantization is not supported, "
                    "use the FP8, NVFP4 or BF16 version")
    return None


def sidecar_recommended(path):
    """The author's settings saved by the Civitai fetch in '<stem>.civitai.json'
    ({'steps': 40, 'guidance': 3.0, 'sampler': 'Euler', ...}), or {} when there is none."""
    import json
    import os
    try:
        with open(os.path.splitext(path)[0] + ".civitai.json", encoding="utf-8") as f:
            return (json.load(f) or {}).get("recommended") or {}
    except Exception:
        return {}


def is_turbo(reco, name=""):
    """True when a 2.1 checkpoint should run on the Turbo schedule: the 8 sigmas saved in the
    base repo, CFG off. False -> the full schedule, with the UI's steps and CFG.
    `reco` is sidecar_recommended(): may be {} (no sidecar) or miss either key. With no
    advice at all: Turbo, what the official files and most Civitai merges are, unless the
    file name says "base" (noct_q_v4_base_nvfp4, merged on the non-distilled 2.1).
    Measured: the official Turbo (no sidecar) is clean on its schedule; FinalCut
    (steps 25, guidance 1.0) and fwaunTune (steps 40, guidance 3.0) both show a grid at 8 steps
    and are clean at their own settings."""
    def number(key, default):
        try:
            return float(reco.get(key))
        except (TypeError, ValueError):
            return default
    if not reco.get("steps"):
        words = re.split(r"[^a-z0-9]+", name.lower())
        if "base" in words and "turbo" not in words:
            return False
    return number("steps", 8) <= TURBO_MAX_STEPS and number("guidance", 1.0) <= 1.5


def remember_venv(is_q21, root=None):
    """Leaves run.bat a mark (cache/last_model_q21) saying whether the last checkpoint loaded was
    a 2.1 one: its question then defaults to the venv that checkpoint needs. Only the launched app does
    it: a test or a script loading a model must not change how the app starts."""
    import os
    if not (VENV_MARK or root):
        return
    mark = os.path.join(root or os.path.dirname(os.path.abspath(__file__)), "cache", "last_model_q21")
    try:
        if is_q21:
            os.makedirs(os.path.dirname(mark), exist_ok=True)
            open(mark, "w").close()
        elif os.path.exists(mark):
            os.remove(mark)
    except OSError:
        pass        # only a default answer: never worth failing a render


def runtime_problem(check_device=True, nvfp4=True):
    """What prevents the 2.1 path in this environment (an actionable str), or None.
    `nvfp4`: the transformer itself is NVFP4 (needs a Blackwell card). The text encoder is
    always the NVFP4 one, dequantized at load time, so comfy-kitchen is needed in any case."""
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    if os.path.isdir(os.path.join(here, ".venv-nvfp4")):
        hint = ("close the app and start it again the same way: every Qwen-Image 2.1 "
                "checkpoint runs from .venv-nvfp4, now the default answer of run.bat and "
                "boot_check.bat (run_nvfp4.bat goes there directly)")
    else:
        hint = "install requirements-nvfp4.txt in a dedicated venv (see README)"
    try:
        import torch
        import diffusers
        import comfy_kitchen  # noqa: F401
    except ImportError as e:
        return f"Qwen-Image 2.1 needs {e.name or e}, absent from this environment; {hint}"
    if not hasattr(diffusers, "QwenImage21Pipeline"):
        return f"this diffusers ({diffusers.__version__}) has no QwenImage21Pipeline: {hint}"
    cuda = tuple(int(x) for x in str(torch.version.cuda or "0").split("."))
    if cuda < _MIN_CUDA:
        return f"Qwen-Image 2.1 needs torch built for CUDA 13 or later, found {torch.version.cuda}: {hint}"
    if check_device:
        if not torch.cuda.is_available():
            return "Qwen-Image 2.1 runs on an NVIDIA GPU only, and none is available"
        if not nvfp4:
            return None
        major = torch.cuda.get_device_properties(0).major
        if major < _MIN_SM_MAJOR:
            return (f"NVFP4 needs a Blackwell card (compute capability 10+), "
                    f"this one is {major}.x")
    return None


def base_keys(keys):
    """The checkpoint's real tensors, without its quantization side keys."""
    return {k for k in keys if not k.endswith(_QUANT_SUFFIXES)}


def expected_keys(keys):
    """The diffusers keys a checkpoint provides: ComfyUI fuses the SwiGLU gate and up
    projections into one matrix (gate rows first), diffusers declares two."""
    out = set()
    for k in base_keys(keys):
        if k.endswith(_FUSED_GATE):
            out |= {k.replace("gate_up", "gate_layer"), k.replace("gate_up", "proj")}
        else:
            out.add(k)
    return out


def encoder_key(k):
    """Text encoder key, ComfyUI layout -> Qwen3VLForConditionalGeneration."""
    for old in ("model.layers.", "model.embed_tokens", "model.norm"):
        if k.startswith(old):
            return "model.language_model." + k[len("model."):]
    return k


def _layer_class():
    import torch.nn as nn
    import torch.nn.functional as F
    from comfy_kitchen.tensor import QuantizedTensor

    class NVFP4Linear(nn.Module):
        """A linear layer on packed weights: the input is quantized too, the product runs
        on the tensor cores. Same inference path as ComfyUI's mixed_precision_ops.Linear."""

        def __init__(self, weight, bias=None):
            super().__init__()
            self.weight = weight
            self.bias = bias

        def forward(self, x):
            q = QuantizedTensor.from_float(x.flatten(0, -2), LAYOUT, scale=None)
            out = F.linear(q, self.weight, self.bias)
            return out.unflatten(0, x.shape[:-1]) if x.ndim > 2 else out

    return NVFP4Linear


def _fp8_class():
    import torch.nn as nn
    import torch.nn.functional as F

    class FP8Linear(nn.Module):
        """A linear layer whose weights stay in FP8 (half of bf16 in memory) and are widened
        to the input's dtype for each call. The per-tensor scale multiplies the output: a
        single number, cheaper there than on the whole matrix."""

        def __init__(self, weight, scale, bias=None):
            super().__init__()
            self.weight = nn.Parameter(weight, requires_grad=False)
            self.register_buffer("scale", scale)
            self.bias = bias

        def forward(self, x):
            out = F.linear(x, self.weight.to(x.dtype)) * self.scale.to(x.dtype)
            return out + self.bias if self.bias is not None else out

    return FP8Linear


def hadamard(n):
    """The ConvRot 'regular' Hadamard matrix (not Sylvester's): this H4 extended by Kronecker
    products, orthonormal and symmetric, so it is its own inverse."""
    import torch
    h4 = torch.tensor([[1., 1., 1., -1.], [1., 1., -1., 1.], [1., -1., 1., 1.], [-1., 1., 1., 1.]])
    h = h4
    while h.shape[0] < n:
        h = torch.kron(h, h4)
    if h.shape[0] != n:
        raise RuntimeError(f"convrot group size {n} is not a power of 4")
    return h / n ** 0.5


def _int8_class():
    import torch.nn as nn
    import torch.nn.functional as F

    class Int8Linear(nn.Module):
        """A linear layer whose weights stay in INT8 (exact in bf16), with one scale per output
        row. ConvRot files store W @ H by groups of inputs: the input gets the same rotation,
        which cancels it. Rotating the weights back instead would need a second, lossy
        quantization."""

        def __init__(self, weight, scale, group=0, bias=None):
            super().__init__()
            self.weight = nn.Parameter(weight, requires_grad=False)
            self.register_buffer("scale", scale.flatten())
            self.register_buffer("rot", hadamard(group).to(weight.device) if group else None)
            self.bias = bias

        def forward(self, x):
            if self.rot is not None:
                x = (x.unflatten(-1, (-1, self.rot.shape[0])) @ self.rot.to(x.dtype)).flatten(-2)
            out = F.linear(x, self.weight.to(x.dtype)) * self.scale.to(x.dtype)
            return out + self.bias if self.bias is not None else out

    return Int8Linear


def to_fp8(t):
    """(float8_e4m3fn weights, float32 per-tensor scale) of a full-precision matrix: the
    largest value maps to 448, the format's maximum."""
    import torch
    t = t.float()
    scale = t.abs().amax().clamp(min=1e-12) / 448.0
    return (t / scale).to(torch.float8_e4m3fn), scale


def stored_as_fp8(file_dtype):
    """Whether a linear weight read as `file_dtype` (safetensors name: "BF16", "F16", "F32")
    is kept in FP8 in memory rather than in bf16. FP8 and NVFP4 weights never come here:
    they stay as they are. Always FP8: a bf16 2.1 transformer (14.2 GB) next to the text
    encoder brought on the card for each new prompt (about 16 GB) peaks near 31 GB, past what a
    32 GB card holds without spilling; in FP8 it takes 7.1 GB."""
    return True


def packed_tensor(f, key, dtype, device, shape=None):
    """QuantizedTensor for the X.weight `key` of an open safetensors file. A packed row holds
    two values per byte, hence the default shape."""
    from comfy_kitchen.tensor import QuantizedTensor, TensorCoreNVFP4Layout as L
    w = f.get_tensor(key).to(device)
    params = L.Params(scale=f.get_tensor(key + "_scale_2").to(device),
                      block_scale=f.get_tensor(key + "_scale").to(device),
                      orig_dtype=dtype,
                      orig_shape=tuple(shape) if shape else (w.shape[0], w.shape[1] * 2))
    return QuantizedTensor(w, LAYOUT, params)


def _fused_forward(self, x):
    gate, up = self.gate_up(x).chunk(2, dim=-1)
    return self.out(self.activation_fn(gate) * up)


def load_transformer(path, base_repo, dtype, device):
    """A QwenImage21Transformer2DModel on `device`, from any 2.1 checkpoint: NVFP4 layers stay
    packed, FP8 (scaled or not) and INT8 (ConvRot or not) layers stay as they are, full-precision layers follow
    stored_as_fp8(). Everything else (norms...) is loaded in `dtype`."""
    import json
    import torch
    import torch.nn as nn
    from accelerate import init_empty_weights
    from diffusers import QwenImage21Transformer2DModel as Model
    from safetensors import safe_open

    cfg = Model.load_config(base_repo, subfolder="transformer")
    with init_empty_weights():
        model = Model.from_config(cfg)
    want = set(model.state_dict())
    NVFP4Linear = _layer_class() if _has_nvfp4(path) else None
    FP8Linear, Int8Linear = _fp8_class(), _int8_class()
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        have = expected_keys(keys)
        if want != have:
            raise RuntimeError(
                f"{path}: not a Qwen-Image 2.1 transformer ({len(want - have)} missing keys, "
                f"e.g. {sorted(want - have)[:2]}; {len(have - want)} unknown, "
                f"e.g. {sorted(have - want)[:2]})")

        def scale_of(mod):
            k = mod + ".weight_scale"
            return (f.get_tensor(k).float() if k in keys else torch.ones(())).to(device)

        def rotation_of(mod):
            k = mod + ".comfy_quant"
            q = json.loads(bytes(f.get_tensor(k).tolist())) if k in keys else {}
            if q.get("format", "int8_tensorwise") != "int8_tensorwise":
                raise RuntimeError(f"{path}: {mod} is in {q['format']}, not supported")
            return int(q.get("convrot_groupsize") or 256) if q.get("convrot") else 0

        real = sorted(base_keys(keys))
        done = set()
        for k in real:
            mod, _, name = k.rpartition(".")
            parent_name, _, child = mod.rpartition(".")
            fused = child == "gate_up"
            if name != "weight" or not (fused or isinstance(model.get_submodule(mod), nn.Linear)):
                continue
            stored = f.get_slice(k).get_dtype().upper()
            bias = None
            if mod + ".bias" in keys:
                bias = nn.Parameter(f.get_tensor(mod + ".bias").to(device, dtype),
                                    requires_grad=False)
                done.add(mod + ".bias")
            if k + "_scale_2" in keys:
                layer = NVFP4Linear(packed_tensor(f, k, dtype, device), bias)
            elif stored == "F8_E4M3":
                layer = FP8Linear(f.get_tensor(k).to(device), scale_of(mod), bias)
            elif stored == "I8":
                layer = Int8Linear(f.get_tensor(k).to(device), scale_of(mod), rotation_of(mod), bias)
            elif stored_as_fp8(stored):
                layer = FP8Linear(*to_fp8(f.get_tensor(k).to(device)), bias)
            elif fused:
                layer = nn.Linear(1, 1, bias=False, device="meta")
                layer.weight = nn.Parameter(f.get_tensor(k).to(device, dtype), requires_grad=False)
                layer.bias = bias
            else:
                continue                # a plain bf16 linear: loaded as a parameter below
            done.add(k)
            parent = model.get_submodule(parent_name)
            if fused:
                # Keep the fused matrix: a packed tensor cannot be split without
                # dequantizing it, so the feed-forward chunks the OUTPUT instead.
                del parent.gate_layer, parent.proj
                parent.gate_up = layer
                parent.forward = types.MethodType(_fused_forward, parent)
            else:
                setattr(parent, child, layer)
        for k in real:
            if k in done:
                continue
            mod, _, name = k.rpartition(".")
            owner = model.get_submodule(mod)
            t = f.get_tensor(k).to(device)
            if t.dtype == torch.float8_e4m3fn:
                t = t.float() * scale_of(mod)   # an FP8 norm weight: widened, not computed in FP8
            t = t.to(dtype) if t.is_floating_point() else t
            if name in owner._parameters:
                setattr(owner, name, nn.Parameter(t, requires_grad=False))
            else:
                owner.register_buffer(name, t)
    return model.eval()


def _has_nvfp4(path):
    """Whether the file holds NVFP4 layers, so comfy-kitchen is only imported when needed."""
    import json
    import struct
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return header_is_nvfp4(json.loads(fh.read(n)))


def load_text_encoder(path, base_repo, dtype, device):
    """The Qwen3-VL encoder dequantized to bf16, on `device`."""
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig, Qwen3VLForConditionalGeneration as Encoder

    cfg = AutoConfig.from_pretrained(base_repo, subfolder="text_encoder")
    with init_empty_weights():
        model = Encoder(cfg)
    target = model.state_dict()
    sd = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for k in base_keys(keys):
            name = encoder_key(k)
            if name not in target:
                raise RuntimeError(f"{path}: unknown text encoder key {k}")
            if k + "_scale_2" in keys:
                t = packed_tensor(f, k, dtype, device, target[name].shape).dequantize()
            else:
                t = f.get_tensor(k).to(device)
            sd[name] = t.to(dtype) if t.is_floating_point() else t
    missing = model.load_state_dict(sd, strict=False, assign=True).missing_keys
    model.tie_weights()
    still = [n for n, p in model.named_parameters() if p.is_meta]
    if still:
        raise RuntimeError(f"{path}: text encoder incomplete, e.g. {still[:2]} "
                           f"(missing: {missing[:2]})")
    return model.eval()


def encoder_on_demand(pipe, device):
    """Keeps the text encoder in RAM and brings it to `device` for each encoding only: resident,
    its 17 GB leave no room for an edit at 1024x1024 on a 32 GB card.
    That round trip costs about 5 s, so text-only prompts are remembered in RAM (a few MB, for
    the life of this pipe). An edit's encoding reads its image and is never remembered."""
    import torch
    encoder = pipe.text_encoder
    encode = pipe.encode_prompt
    encoder.to("cpu")
    memo = {}

    def on_device(values):
        return tuple(v.to(device) if hasattr(v, "to") else v for v in values)

    def encode_on_device(*args, **kwargs):
        prompt = kwargs.get("prompt", args[0] if args else None)
        key = None
        if (isinstance(prompt, str) and len(args) <= 1 and kwargs.get("image") is None
                and kwargs.get("prompt_embeds") is None):
            key = (prompt, kwargs.get("num_images_per_prompt", 1))
            if key in memo:
                return on_device(memo[key])
        encoder.to(device)
        try:
            out = encode(*args, **kwargs)
        finally:
            encoder.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if key is not None:
            if len(memo) >= _PROMPT_MEMO_MAX:
                memo.pop(next(iter(memo)))
            memo[key] = tuple(v.to("cpu") if hasattr(v, "to") else v for v in out)
        return out

    pipe.encode_prompt = encode_on_device
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def prefetch(checkpoints_dir, log=print):
    """Downloads everything the first render needs, for install.bat: the transformer straight
    into the checkpoints folder (no second copy in the HF cache), the encoder, and the base
    repo's small parts (its bf16 transformer and encoder weights are never read)."""
    import os
    import shutil
    from huggingface_hub import hf_hub_download, snapshot_download
    name = os.path.basename(DEFAULT_TRANSFORMER_FILE)
    dest = os.path.join(checkpoints_dir, name)
    if os.path.isfile(dest):
        log(f"{name} already in {checkpoints_dir}")
    else:
        os.makedirs(checkpoints_dir, exist_ok=True)
        log(f"downloading {name} (5.7 GB) into {checkpoints_dir} ...")
        got = hf_hub_download(DEFAULT_ENCODER_REPO, DEFAULT_TRANSFORMER_FILE, local_dir=checkpoints_dir)
        os.replace(got, dest)
        shutil.rmtree(os.path.join(checkpoints_dir, os.path.dirname(DEFAULT_TRANSFORMER_FILE)),
                      ignore_errors=True)
    log("downloading the text encoder (9.3 GB) into the HF cache ...")
    resolve_encoder()
    log(f"downloading the VAE and configs of {DEFAULT_BASE_REPO} ...")
    snapshot_download(DEFAULT_BASE_REPO, allow_patterns=[
        "model_index.json", "processor/*", "scheduler/*", "text_encoder/*.json",
        "transformer/config.json", "vae/*"])


def resolve_encoder(source=""):
    """A local encoder file when one is configured, otherwise the Hub's (downloaded once)."""
    if source:
        return source
    from huggingface_hub import hf_hub_download
    return hf_hub_download(DEFAULT_ENCODER_REPO, DEFAULT_ENCODER_FILE)
