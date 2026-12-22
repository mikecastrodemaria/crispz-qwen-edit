"""Tests provenance IA (cz_provenance): watermark TrustMark + lecture C2PA.

CPU only. Les tests TrustMark/C2PA sont SKIP si la dep optionnelle manque
(cas du CI, qui n'installe pas requirements-extra.txt).

Run:  .venv/Scripts/python tests/test_provenance.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image  # noqa: E402

import cz_provenance as czprov  # noqa: E402
from cz_core import CONFIG  # noqa: E402

TMP = tempfile.mkdtemp(prefix="cz_prov_")
SKIPPED = []


def _img(w=400, h=300):
    im = Image.new("RGB", (w, h))
    px = im.load()
    for y in range(h):
        for x in range(0, w, 7):
            px[x, y] = ((x * 3) % 256, (y * 5) % 256, (x + y) % 256)
    return im


def test_wm_id_truncates_to_ascii9():
    old = CONFIG.get("provenance_wm_id")
    try:
        CONFIG["provenance_wm_id"] = "supersonique-studio"
        assert czprov.wm_id() == "supersoni"
        CONFIG["provenance_wm_id"] = "créé№"     # non-ASCII vire
        assert czprov.wm_id() == "cr"
        CONFIG["provenance_wm_id"] = ""
        assert czprov.wm_id() == "crispzAI"      # defaut
    finally:
        CONFIG["provenance_wm_id"] = old
        if old is None:
            CONFIG.pop("provenance_wm_id", None)


def test_wm_enabled_follows_config_and_availability():
    old = CONFIG.get("provenance_watermark")
    try:
        CONFIG["provenance_watermark"] = "off"
        assert not czprov.wm_enabled()
        CONFIG["provenance_watermark"] = "on"
        assert czprov.wm_enabled() == czprov.TRUSTMARK_AVAILABLE
    finally:
        CONFIG["provenance_watermark"] = old
        if old is None:
            CONFIG.pop("provenance_watermark", None)


def test_wm_apply_roundtrip():
    if not czprov.TRUSTMARK_AVAILABLE:
        SKIPPED.append("wm_apply_roundtrip (trustmark absent)")
        return
    old = CONFIG.get("provenance_wm_id")
    try:
        CONFIG["provenance_wm_id"] = "czTEST"
        out = czprov.wm_apply(_img())
        assert out.size == (400, 300) and out.mode == "RGB"
        present, secret = czprov.wm_read(out)
        assert present and secret == "czTEST"
        # negatif: image vierge -> pas de watermark
        present, _ = czprov.wm_read(_img())
        assert not present
    finally:
        CONFIG["provenance_wm_id"] = old
        if old is None:
            CONFIG.pop("provenance_wm_id", None)


def test_wm_survives_png_and_jpg_save():
    if not czprov.TRUSTMARK_AVAILABLE:
        SKIPPED.append("wm_survives_save (trustmark absent)")
        return
    from cz_imageio import save_image
    old_on, old_id = CONFIG.get("provenance_watermark"), CONFIG.get("provenance_wm_id")
    try:
        CONFIG["provenance_watermark"] = "on"
        CONFIG["provenance_wm_id"] = "czTEST"
        for fmt in ("png", "jpg"):
            dst = os.path.join(TMP, f"wm.{fmt}")
            save_image(_img(), dst, fmt)
            present, secret = czprov.wm_read(dst)
            assert present and secret == "czTEST", f"watermark perdu en {fmt}"
    finally:
        CONFIG["provenance_watermark"] = old_on
        CONFIG["provenance_wm_id"] = old_id
        for k, v in (("provenance_watermark", old_on), ("provenance_wm_id", old_id)):
            if v is None:
                CONFIG.pop(k, None)


def test_save_image_untouched_when_off():
    from cz_imageio import save_image
    old = CONFIG.get("provenance_watermark")
    try:
        CONFIG["provenance_watermark"] = "off"
        src = _img()
        dst = os.path.join(TMP, "plain.png")
        save_image(src, dst, "png")
        with Image.open(dst) as im:
            assert im.convert("RGB").tobytes() == src.tobytes()  # pixels intacts
    finally:
        CONFIG["provenance_watermark"] = old
        if old is None:
            CONFIG.pop("provenance_watermark", None)


def test_c2pa_none_on_plain_image():
    if not czprov.C2PA_AVAILABLE:
        SKIPPED.append("c2pa_none (c2pa-python absent)")
        return
    p = os.path.join(TMP, "noc2pa.png")
    _img(64, 64).save(p)
    assert czprov.read_c2pa(p) is None


def test_provenance_markdown_never_raises():
    md = czprov.provenance_markdown(os.path.join(TMP, "missing.png"))
    assert "Provenance" in md
    p = os.path.join(TMP, "md.png")
    _img(64, 64).save(p)
    md = czprov.provenance_markdown(p, check_wm=False)
    assert "Provenance" in md and "never means" in md


if __name__ == "__main__":
    for fn in (test_wm_id_truncates_to_ascii9,
               test_wm_enabled_follows_config_and_availability,
               test_wm_apply_roundtrip, test_wm_survives_png_and_jpg_save,
               test_save_image_untouched_when_off,
               test_c2pa_none_on_plain_image,
               test_provenance_markdown_never_raises):
        fn()
        print(f"OK {fn.__name__}")
    for s in SKIPPED:
        print(f"SKIP {s}")
    print("All provenance tests passed.")
