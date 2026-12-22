"""Unit tests for the 'auto' CPU-offload resolution (cz_hw + cz_pipeline wiring).

Run:  .venv/Scripts/python tests/test_hw.py
No GPU needed: torch is stubbed for every resolver test.
"""
import json
import os
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cz_hw  # noqa: E402

GB = 1024 ** 3


def _fake_torch(free_gb=None, total_gb=32, name="FakeGPU 5090"):
    """Torch stub: free_gb=None -> no CUDA."""
    cuda = SimpleNamespace(
        is_available=lambda: free_gb is not None,
        mem_get_info=lambda: (int(free_gb * GB), int(total_gb * GB)),
        get_device_properties=lambda i: SimpleNamespace(
            name=name, total_memory=int(total_gb * GB)),
    )
    return SimpleNamespace(cuda=cuda, __version__="2.8.0",
                           version=SimpleNamespace(cuda="12.8"))


def _tmp_profile():
    d = tempfile.mkdtemp()
    return os.path.join(d, "hw_profile.json")


def test_explicit_modes_pass_through():
    for m in ("none", "model", "sequential"):
        mode, why = cz_hw.resolve(m, footprint_gb=19, torch_mod=_fake_torch(1))
        assert mode == m and why == "explicit setting"
    # la casse / les espaces ne comptent pas
    mode, _ = cz_hw.resolve(" Model ", footprint_gb=19, torch_mod=_fake_torch(1))
    assert mode == "model"


def test_non_cuda_resolves_to_none():
    mode, why = cz_hw.resolve("auto", footprint_gb=19, torch_mod=_fake_torch(None))
    assert mode == "none" and "non-CUDA" in why


def test_enough_free_vram_promotes_none():
    # 30 Go libres >= 19 + 2.5 -> none (cas 5090 32 Go, carte libre)
    mode, why = cz_hw.resolve("auto", footprint_gb=19,
                              torch_mod=_fake_torch(30, 32))
    assert mode == "none" and ">=" in why


def test_tight_vram_falls_back_to_model():
    # Incident A4500: 20 Go total, ~18.6 libres < 19 + 2.5 -> model
    mode, why = cz_hw.resolve("auto", footprint_gb=19,
                              torch_mod=_fake_torch(18.6, 20))
    assert mode == "model" and "<" in why


def test_small_card_falls_back_to_sequential():
    mode, _ = cz_hw.resolve("auto", footprint_gb=19, torch_mod=_fake_torch(6, 8))
    assert mode == "sequential"


def test_margin_scales_with_pixels():
    assert cz_hw.activation_margin_gb(1024, 1024) == 2.5
    assert cz_hw.activation_margin_gb(512, 512) == 2.5          # plancher
    assert abs(cz_hw.activation_margin_gb(2048, 2048) - 10.0) < 1e-6
    # 30 libres suffisent a 1024^2 mais pas pour un besoin 19 + 11.5 a 2048x2304
    mode, _ = cz_hw.resolve("auto", footprint_gb=19, width=2048, height=2304,
                            torch_mod=_fake_torch(30, 32))
    assert mode == "model"


def test_verdict_is_cached_in_profile():
    path = _tmp_profile()
    t = _fake_torch(30, 32)
    mode, _ = cz_hw.resolve("auto", footprint_gb=19, model_id="m1", dtype="bf16",
                            profile_path=path, torch_mod=t)
    assert mode == "none"
    prof = json.load(open(path, encoding="utf-8"))
    assert len(prof) == 1
    entry = next(iter(prof.values()))
    assert entry["mode"] == "none" and entry["free_at_test"] == 30.0
    # 2e resolution: la VRAM a change (autre app ouverte) mais le verdict CACHE
    # est servi -> stable entre boots; retest=True force un nouveau test.
    mode2, why2 = cz_hw.resolve("auto", footprint_gb=19, model_id="m1", dtype="bf16",
                                profile_path=path, torch_mod=_fake_torch(5, 32))
    assert mode2 == "none" and "cached" in why2
    mode3, _ = cz_hw.resolve("auto", footprint_gb=19, model_id="m1", dtype="bf16",
                             profile_path=path, torch_mod=_fake_torch(5, 32),
                             retest=True)
    assert mode3 == "model"


def test_profile_key_separates_gpu_model_dtype():
    t20 = _fake_torch(18, 20, name="A4500")
    t32 = _fake_torch(30, 32, name="5090")
    keys = {cz_hw.profile_key("m1", "bf16", t20), cz_hw.profile_key("m1", "bf16", t32),
            cz_hw.profile_key("m2", "bf16", t32), cz_hw.profile_key("m1", "fp8", t32)}
    assert len(keys) == 4


def test_runtime_downgrade_is_recorded_and_wins_next_boot():
    path = _tmp_profile()
    t = _fake_torch(30, 32)
    mode, _ = cz_hw.resolve("auto", footprint_gb=19, model_id="m1", dtype="bf16",
                            profile_path=path, torch_mod=t)
    assert mode == "none"
    cz_hw.record_downgrade(path, "m1", "bf16", "model", "VRAM saturated", torch_mod=t)
    mode2, why2 = cz_hw.resolve("auto", footprint_gb=19, model_id="m1", dtype="bf16",
                                profile_path=path, torch_mod=t)
    assert mode2 == "model" and "downgrade" in why2


def test_corrupt_profile_is_tolerated():
    path = _tmp_profile()
    with open(path, "w", encoding="utf-8") as f:
        f.write("{not json")
    mode, _ = cz_hw.resolve("auto", footprint_gb=19, model_id="m1", dtype="bf16",
                            profile_path=path, torch_mod=_fake_torch(30, 32))
    assert mode == "none"
    # et le fichier est repare (reecrit) par le nouveau verdict
    assert json.load(open(path, encoding="utf-8"))


def test_vram_saturated():
    assert cz_hw.vram_saturated(torch_mod=_fake_torch(0.3, 32))
    assert not cz_hw.vram_saturated(torch_mod=_fake_torch(4.0, 32))
    assert not cz_hw.vram_saturated(torch_mod=_fake_torch(None))   # pas de CUDA


def test_pipeline_set_offload_mode_unknown_falls_back_to_auto():
    import cz_pipeline as P
    old = P.OFFLOAD_MODE
    try:
        P.set_offload_mode("bogus")
        assert P.OFFLOAD_MODE == "auto"
        assert P.OFFLOAD_CHOICES[0] == "auto"
        P.set_offload_mode("model")
        assert P.OFFLOAD_MODE == "model"
        assert "explicit" in P.offload_status()
    finally:
        P.set_offload_mode(old)


def test_pipeline_footprint_config_override():
    import cz_pipeline as P
    old = P.CONFIG
    try:
        P.CONFIG = {}
        assert P._model_footprint_gb() == 57.0
        P.CONFIG = {"model_footprint_gb": 41}
        assert P._model_footprint_gb() == 41.0
        P.CONFIG = {"model_footprint_gb": "abc"}
        assert P._model_footprint_gb() == 57.0
    finally:
        P.CONFIG = old


def test_env_and_config_are_honoured_at_import():
    """CZ_OFFLOAD (puis default_cpu_offload) initialisent OFFLOAD_MODE; une valeur
    inconnue retombe sur auto. Verifie dans un sous-process (import frais)."""
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    py = os.path.join(root, ".venv", "Scripts", "python.exe")
    if not os.path.isfile(py):
        py = sys.executable
    for env_val, expected in (("model", "model"), ("bogus", "auto")):
        env = dict(os.environ, CZ_OFFLOAD=env_val, PYTHONUTF8="1")
        out = subprocess.run(
            [py, "-c", "import cz_pipeline; print('MODE=' + cz_pipeline.OFFLOAD_MODE)"],
            capture_output=True, text=True, cwd=root, env=env, timeout=600)
        assert f"MODE={expected}" in out.stdout, (env_val, out.stdout[-500:], out.stderr[-500:])


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"OK  {fn.__name__}")
    print(f"\n{len(fns)} test(s) OK")
