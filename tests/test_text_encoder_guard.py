"""Un encodeur texte Qwen2.5-VL (fichier ComfyUI fp8 'text encoder') range dans le
dossier checkpoints n'est PAS un modele d'image: il doit etre ecarte avec sa raison
(pas dequantifie, pas propose dans les listes). Header synthetique, rien de lourd.
Run:  .venv/Scripts/python tests/test_text_encoder_guard.py"""
import os
import sys
import json
import struct
import shutil
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cz_pipeline as P  # noqa: E402


def _write_safetensors(path, keys, dtype="F8_E4M3"):
    """Ecrit un .safetensors minimal: chaque cle = un tenseur [1] d'un octet."""
    header, off = {}, 0
    for k in keys:
        header[k] = {"dtype": dtype, "shape": [1], "data_offsets": [off, off + 1]}
        off += 1
    hb = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(b"\x00" * off)


def test_text_encoder_file_is_rejected_with_a_reason():
    d = tempfile.mkdtemp(prefix="cz_te_")
    try:
        te = os.path.join(d, "qwenImageEdit_qwen25Vl7bFp8Scaled.safetensors")
        _write_safetensors(te, ["model.embed_tokens.weight", "lm_head.weight"]
                           + [f"model.layers.{i}.self_attn.q_proj.weight" for i in range(4)]
                           + [f"visual.blocks.{i}.attn.qkv.weight" for i in range(2)])
        why = P._safetensors_unsupported(te)
        assert why and "text encoder" in why, why
        # un vrai transformer (blocs de diffusion) passe toujours
        dit = os.path.join(d, "qwen_image_edit_fp8.safetensors")
        _write_safetensors(dit, ["img_in.weight", "txt_in.weight"]
                           + [f"transformer_blocks.{i}.attn.to_q.weight" for i in range(4)])
        assert P._safetensors_unsupported(dit) is None
        # layout ComfyUI prefixe: idem
        dit2 = os.path.join(d, "comfy.safetensors")
        _write_safetensors(dit2, [f"model.diffusion_model.transformer_blocks.{i}.attn.to_q.weight"
                                  for i in range(4)])
        assert P._safetensors_unsupported(dit2) is None
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"OK {fn.__name__}")
    print(f"All {len(tests)} text-encoder guard tests passed.")
