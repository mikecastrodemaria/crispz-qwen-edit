"""Tests du choix automatique borne de la tuile de refine (_pick_refine_tile).
Run:  .venv/Scripts/python tests/test_refine_tile.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cz_pipeline as P  # noqa: E402
from cz_core import REFINE_TILE_CHOICES  # noqa: E402

OV = 64

# On teste l'ALGORITHME: un config.txt local qui figerait auto_refine_tile
# court-circuiterait le calcul et rendrait ces tests faux-negatifs.
P._AUTO_TILE_SIZE = "auto"


def _area(w, h, tile, overlap=OV):
    """Surface reellement diffusee. C'est elle qui fait le temps de la passe: le cout
    par pixel est plat de 768 a 1024 (mesure 1.78 / 1.83 / 1.79 us/px sur RTX 5090)."""
    step = max(16, tile - overlap)
    return len(range(0, w, step)) * len(range(0, h, step)) * tile * tile


def test_stays_within_bounds():
    for w, h in [(4096, 4096), (1000, 1000), (9000, 300), (1, 1)]:
        assert P._AUTO_TILE_MIN <= P._pick_refine_tile(w, h, OV) <= P._AUTO_TILE_MAX


def test_never_worse_than_the_old_hardcoded_1024():
    """Le 1024 fige debordait: sur 4096 le pas de 960 rabat la derniere tuile, qui
    recouvre la precedente sur 832px au lieu de 64 -> 1.56x la surface de l'image."""
    for w, h in [(4096, 4096), (3072, 3072), (2048, 2048), (3840, 2160), (2688, 1536)]:
        tile = P._pick_refine_tile(w, h, OV)
        assert _area(w, h, tile) <= _area(w, h, 1024)


def test_4096_picks_896():
    """Cas mesure: 896 -> 36.7s contre 46.9s a 1024, meme nombre de tuiles (25)."""
    assert P._pick_refine_tile(4096, 4096, OV) == 896


def test_minimises_the_tiled_surface():
    for w, h in [(4096, 4096), (2560, 1440), (2688, 1536), (5120, 2880)]:
        best = _area(w, h, P._pick_refine_tile(w, h, OV))
        for t in range(P._AUTO_TILE_MIN, P._AUTO_TILE_MAX + 1, 32):
            assert _area(w, h, t) >= best


def test_ties_keep_the_largest_tile():
    """A surface egale on prend la plus grande: moins de coutures, plus de contexte."""
    w = h = 4096
    tile = P._pick_refine_tile(w, h, OV)
    equals = [t for t in range(P._AUTO_TILE_MIN, P._AUTO_TILE_MAX + 1, 32)
              if _area(w, h, t) == _area(w, h, tile)]
    assert tile == max(equals)


def test_overlap_is_taken_into_account():
    """L'overlap change le pas donc la grille: le choix doit suivre."""
    picks = {ov: P._pick_refine_tile(4096, 4096, ov) for ov in (0, 64, 128, 256)}
    for ov, tile in picks.items():
        assert _area(4096, 4096, tile, ov) <= _area(4096, 4096, 1024, ov)


def test_config_can_force_a_fixed_size():
    saved = P._AUTO_TILE_SIZE
    try:
        P._AUTO_TILE_SIZE = "auto"
        auto = P._pick_refine_tile(4096, 4096, OV)
        P._AUTO_TILE_SIZE = "1024"
        assert P._pick_refine_tile(4096, 4096, OV) == 1024
        P._AUTO_TILE_SIZE = "900"                     # aligne sur un multiple de 32
        assert P._pick_refine_tile(4096, 4096, OV) == 896
        for junk in ("bogus", "", "0"):               # invalide ou vide -> automatique
            P._AUTO_TILE_SIZE = junk
            assert P._pick_refine_tile(4096, 4096, OV) == auto
    finally:
        P._AUTO_TILE_SIZE = saved


def test_dropdown_offers_auto_first():
    values = [v for _, v in REFINE_TILE_CHOICES]
    assert REFINE_TILE_CHOICES[0] == ("Auto", 0)
    assert len(set(values)) == len(values)
    assert 1024 in values                             # l'ancien defaut reste selectionnable


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"OK {fn.__name__}")
    print(f"All {len(tests)} refine-tile tests passed.")
