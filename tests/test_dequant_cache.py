"""Unit tests for the dequant disk cache (ported from crispz-studio).
Synthetic tensors only, no GPU, no model.

Run:  .venv/Scripts/python tests/test_dequant_cache.py
"""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

import cz_pipeline as czp  # noqa: E402

TMP = tempfile.mkdtemp(prefix="cz_dqcache_")


def _src(name):
    p = os.path.join(TMP, name)
    save_file({"w": torch.randn(4, 4).to(torch.bfloat16)}, p)
    return p


def _with_cache(dirname, cap_gb=60):
    old_cfg, old_cap = czp._DQ_CACHE_CFG, czp.DEQUANT_CACHE_MAX_GB
    czp._DQ_CACHE_CFG = os.path.join(TMP, dirname)
    czp.DEQUANT_CACHE_MAX_GB = cap_gb
    return old_cfg, old_cap


def _restore(old):
    czp._DQ_CACHE_CFG, czp.DEQUANT_CACHE_MAX_GB = old


def test_cache_path_is_stable_and_keyed_on_content():
    old = _with_cache("c1")
    try:
        p = _src("a.safetensors")
        first = czp._dequant_cache_path(p)
        assert first == czp._dequant_cache_path(p)          # stable
        time.sleep(0.02)
        with open(p, "ab") as f:                            # contenu change
            f.write(b"x")
        os.utime(p, (time.time() + 5, time.time() + 5))
        assert czp._dequant_cache_path(p) != first          # cle differente
    finally:
        _restore(old)


def test_store_then_reload_roundtrip():
    old = _with_cache("c2")
    try:
        p = _src("b.safetensors")
        sd = {"x.weight": torch.randn(8, 8).to(czp.DTYPE)}
        czp._dequant_cache_store(p, sd)
        dst = czp._dequant_cache_path(p)
        assert os.path.isfile(dst)
        back = load_file(dst)
        assert torch.equal(back["x.weight"], sd["x.weight"])
    finally:
        _restore(old)


def test_cache_disabled_by_config():
    old = _with_cache("unused")
    try:
        czp._DQ_CACHE_CFG = "off"
        assert czp._dequant_cache_dir() is None
        assert czp._dequant_cache_path(_src("c.safetensors")) is None
        czp._dequant_cache_store(_src("d.safetensors"), {"w": torch.zeros(2)})
    finally:
        _restore(old)


def test_prune_evicts_least_recently_used():
    old = _with_cache("c3", cap_gb=1e-7)      # ~100 octets
    try:
        p1, p2 = _src("e.safetensors"), _src("f.safetensors")
        czp._dequant_cache_store(p1, {"w": torch.randn(16, 16).to(czp.DTYPE)})
        time.sleep(0.05)
        czp._dequant_cache_store(p2, {"w": torch.randn(16, 16).to(czp.DTYPE)})
        d = czp._dequant_cache_dir()
        left = [f for f in os.listdir(d) if f.endswith(".safetensors")]
        assert len(left) == 1, "LRU eviction expected"
    finally:
        _restore(old)


def test_prune_keeps_the_entry_just_written():
    old = _with_cache("c4", cap_gb=1e-7)
    try:
        p = _src("g.safetensors")
        czp._dequant_cache_store(p, {"w": torch.randn(16, 16).to(czp.DTYPE)})
        dst = czp._dequant_cache_path(p)
        assert os.path.isfile(dst), "the just-written entry must survive its own prune"
    finally:
        _restore(old)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"OK {fn.__name__}")
    print(f"All {len(tests)} dequant-cache tests passed.")
