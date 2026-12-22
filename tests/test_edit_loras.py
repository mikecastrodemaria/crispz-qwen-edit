"""Tests des presets de LoRA d'EDITION (cz_edit_loras + cz_pipeline.set_edit_loras /
_apply_edit_loras + protocole op edit). Aucun modele charge, aucun telechargement:
huggingface_hub est remplace par un faux module.
Run:  .venv/Scripts/python tests/test_edit_loras.py"""
import os
import sys
import types
import shutil
import tempfile
import contextlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image  # noqa: E402

import cz_pipeline as P  # noqa: E402
import cz_edit_loras as EL  # noqa: E402
import cz_protocol as cp  # noqa: E402


class FakePipe:
    """Registre PEFT simule (meme modele que tests/test_lora_hotswap.py)."""

    def __init__(self):
        self.calls = []
        self.adapters = {}

    def unload_lora_weights(self):
        self.calls.append(("unload",))

    def get_list_adapters(self):
        return {"transformer": list(self.adapters)} if self.adapters else {}

    def delete_adapters(self, names):
        names = [names] if isinstance(names, str) else list(names)
        self.calls.append(("delete", tuple(names)))
        for n in names:
            self.adapters.pop(n, None)

    def load_lora_weights(self, folder, weight_name=None, adapter_name=None, **kw):
        self.calls.append(("load", weight_name, adapter_name))
        self.adapters[adapter_name] = weight_name

    def set_adapters(self, names, weights):
        self.calls.append(("set_adapters", tuple(names), tuple(weights)))


@contextlib.contextmanager
def _fake_hub(downloads):
    """huggingface_hub.hf_hub_download factice: ecrit un petit fichier et note l'appel."""
    d = tempfile.mkdtemp(prefix="cz_hub_")
    mod = types.ModuleType("huggingface_hub")

    def hf_hub_download(repo, filename, **kw):
        downloads.append((repo, filename))
        p = os.path.join(d, "blob")
        with open(p, "wb") as f:
            f.write(b"lora")
        return p

    mod.hf_hub_download = hf_hub_download
    old = sys.modules.get("huggingface_hub")
    sys.modules["huggingface_hub"] = mod
    try:
        yield
    finally:
        if old is not None:
            sys.modules["huggingface_hub"] = old
        else:
            sys.modules.pop("huggingface_hub", None)
        shutil.rmtree(d, ignore_errors=True)


@contextlib.contextmanager
def _loras_dir():
    d = tempfile.mkdtemp(prefix="cz_editlora_")
    old_dir, old_edit, old_applied, old_on = (P.LORAS_DIR, list(P.EDIT_LORAS),
                                              list(P._APPLIED_EDIT_LORAS), P.EDIT_LORAS_ENABLED)
    old_extra = list(P.LORAS_EXTRA_DIRS)      # les prefs reelles peuvent pointer une vraie bibliotheque
    P.LORAS_DIR = d
    P.LORAS_EXTRA_DIRS = []
    P.EDIT_LORAS, P._APPLIED_EDIT_LORAS, P.EDIT_LORAS_ENABLED = [], [], True
    try:
        yield d
    finally:
        P.LORAS_DIR, P.EDIT_LORAS, P._APPLIED_EDIT_LORAS, P.EDIT_LORAS_ENABLED = (
            old_dir, old_edit, old_applied, old_on)
        P.LORAS_EXTRA_DIRS = old_extra
        shutil.rmtree(d, ignore_errors=True)


def test_registry_lists_the_upstream_presets_with_prompts():
    names = EL.names()
    assert len(names) >= 19
    for n in ("Photo-to-Anime", "Upscaler", "Any-Light", "Multiple-Angles"):
        assert n in names
        s = EL.spec(n)
        assert s["repo"] and s["weights"] and s["adapter_name"] and s["prompt"]
    assert EL.spec("Any-Light")["inputs"] == 2          # input + reference de lumiere
    assert EL.spec("photo-to-anime") is EL.spec("Photo-to-Anime")   # adapter_name / casse
    assert EL.canonical_name("upscale-2k") == "Upscaler"
    assert EL.spec("nope") is None
    assert EL.strip_label("Photo-to-Anime ⬇") == "Photo-to-Anime"
    assert EL.strip_label("Photo-to-Anime ✓") == "Photo-to-Anime"
    cat = EL.catalog()
    assert {c["name"] for c in cat} == set(names)
    assert all("downloaded" in c for c in cat)


def test_resolve_downloads_once_under_an_ascii_name():
    dl = []
    with _loras_dir() as d, _fake_hub(dl):
        assert not EL.is_downloaded("Multiple-Angles")
        p = EL.resolve("Multiple-Angles")
        # nom upstream chinois (镜头转换.safetensors) -> <adapter_name>.safetensors
        assert p == os.path.join(d, EL.SUBDIR, "multiple-angles.safetensors")
        assert os.path.isfile(p) and EL.is_downloaded("Multiple-Angles")
        assert dl == [("dx8152/Qwen-Edit-2509-Multiple-angles", "镜头转换.safetensors")]
        assert EL.resolve("Multiple-Angles") == p and len(dl) == 1   # cache disque
        assert EL.status_label("Multiple-Angles").endswith("✓")
        assert EL.status_label("Upscaler").endswith("⬇")
        try:
            EL.resolve("Upscaler", download=False)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("download=False must not fetch")
        try:
            EL.resolve("does-not-exist")
        except KeyError:
            pass
        else:
            raise AssertionError("unknown preset must raise")


def test_set_edit_loras_keeps_a_separate_set_from_the_base_loras():
    dl = []
    with _loras_dir() as d, _fake_hub(dl):
        base_before = list(P.LORAS)
        P.set_edit_loras([("Photo-to-Anime ⬇", 0.8), ("None", 1.0)])
        assert P.LORAS == base_before                       # le base ne bouge pas
        assert [(os.path.basename(p), w) for p, w in P.EDIT_LORAS] == \
            [("photo-to-anime.safetensors", 0.8)]
        # un fichier local (relatif a LORAS_DIR) reste accepte
        local = os.path.join(d, "my_edit.safetensors")
        open(local, "wb").write(b"x")
        P.set_edit_loras([("my_edit.safetensors", 1.0)])
        assert P.EDIT_LORAS == [(local, 1.0)]


def test_apply_edit_loras_hot_swaps_on_the_edit_pipe_and_obeys_the_checkbox():
    dl = []
    with _loras_dir(), _fake_hub(dl):
        pipe = FakePipe()
        P.set_edit_loras([("Photo-to-Anime", 1.0)])
        P._apply_edit_loras(pipe)
        assert ("load", "photo-to-anime.safetensors", "cz_lora_0") in pipe.calls
        assert pipe.calls[-1] == ("set_adapters", ("cz_lora_0",), (1.0,))
        n = len(pipe.calls)
        P._apply_edit_loras(pipe)                           # rien a faire
        assert len(pipe.calls) == n
        # poids seul -> set_adapters en place
        P.set_edit_loras([("Photo-to-Anime", 0.5)])
        P._apply_edit_loras(pipe)
        assert pipe.calls[-1] == ("set_adapters", ("cz_lora_0",), (0.5,))
        assert not any(c[0] == "load" for c in pipe.calls[n:])
        # case decochee -> adaptateurs retires, jeu memorise
        P.set_edit_loras_enabled(False)
        P._apply_edit_loras(pipe)
        assert pipe.adapters == {} and P._APPLIED_EDIT_LORAS == []
        assert P.EDIT_LORAS and P.EDIT_LORAS[0][1] == 0.5
        # recochee -> reposes
        P.set_edit_loras_enabled(True)
        P._apply_edit_loras(pipe)
        assert pipe.adapters == {"cz_lora_0": "photo-to-anime.safetensors"}


def test_apply_edit_loras_failure_is_an_error_not_a_silent_edit():
    with _loras_dir(), _fake_hub([]):
        class Broken(FakePipe):
            def load_lora_weights(self, *a, **k):
                raise RuntimeError("PEFT backend is required")
        P.set_edit_loras([("Photo-to-Anime", 1.0)])
        try:
            P._apply_edit_loras(Broken())
        except RuntimeError as e:
            assert "edit LoRA" in str(e)
        else:
            raise AssertionError("a failed edit LoRA must raise")


class _FakePipeModule(types.ModuleType):
    LORA_WEIGHT = 1.0

    def __init__(self):
        super().__init__("cz_pipeline")
        self.base_slots, self.edit_slots, self.enabled, self.omni_calls = [], None, None, []

    def set_loras(self, slots):
        self.base_slots.append(slots)

    def set_edit_loras(self, slots):
        self.edit_slots = slots

    def set_edit_loras_enabled(self, on):
        self.enabled = on

    def generate_omni(self, refs, prompt, negative, w, h, steps, seed,
                      guidance=None, honor_size=False, **kw):
        self.omni_calls.append({"guidance": guidance, "honor_size": honor_size,
                                "size": (w, h), **kw})
        return Image.new("RGB", (w, h))

    def txt2img_run(self, *a, **k):
        raise AssertionError("edit must not hit txt2img")


@contextlib.contextmanager
def _fake_protocol_pipe():
    mod = _FakePipeModule()
    old = sys.modules.get("cz_pipeline")
    old_omni = cp._omni_configured
    sys.modules["cz_pipeline"] = mod
    cp._omni_configured = lambda: True
    try:
        yield mod
    finally:
        cp._omni_configured = old_omni
        sys.modules["cz_pipeline"] = old


def test_protocol_edit_routes_preset_names_to_the_edit_set():
    d = tempfile.mkdtemp(prefix="cz_editp_")
    try:
        src = os.path.join(d, "in.png")
        Image.new("RGB", (640, 480), "#222").save(src)
        with _fake_protocol_pipe() as mod:
            spec, w = cp.validate_spec(
                {"protocol": 1, "input": src, "prompt": "Transform into anime.",
                 "loras": ["Photo-to-Anime", "extra.safetensors:0.7"],
                 "guidance": 1.0, "out_dir": d}, op="edit")
            assert spec["size_explicit"] is False and spec["guidance"] == 1.0
            assert not [x for x in w if "guidance" in x]     # applique, pas un warning
            res = cp.run_gen(spec, w)
            assert res["ok"]
            assert mod.edit_slots == [("Photo-to-Anime", 1.0), ("extra.safetensors", 0.7)]
            assert mod.enabled is True
            assert mod.base_slots == []                       # jamais sur le base
            assert mod.omni_calls[0]["guidance"] == 1.0
            assert mod.omni_calls[0]["honor_size"] is False
            # taille explicite (preset Upscaler) -> transmise au pipe
            spec, w = cp.validate_spec(
                {"protocol": 1, "input": src, "prompt": "Upscale to 4K.",
                 "loras": ["upscale-2k"], "width": 1280, "height": 960,
                 "out_dir": d}, op="edit")
            assert spec["size_explicit"] is True
            cp.run_gen(spec, w)
            assert mod.omni_calls[-1]["honor_size"] is True
            assert mod.omni_calls[-1]["size"] == (1280, 960)
            # sans loras: le jeu d'edition est VIDE pour cet appel (spec autonome)
            spec, w = cp.validate_spec({"protocol": 1, "input": src, "prompt": "x",
                                        "out_dir": d}, op="edit")
            cp.run_gen(spec, w)
            assert mod.edit_slots == []
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_caps_announce_the_edit_presets_without_downloading():
    dl = []
    with _loras_dir(), _fake_hub(dl), _fake_protocol_pipe():
        caps = cp.caps_dict()
        assert caps["supports"]["edit_presets"] is True
        names = [e["name"] for e in caps["edit_loras"]]
        assert "Photo-to-Anime" in names and "Any-Light" in names
        two = [e for e in caps["edit_loras"] if e["name"] == "Any-Light"][0]
        assert two["inputs"] == 2 and two["downloaded"] is False
        assert dl == []


@contextlib.contextmanager
def _extra_dir():
    d = tempfile.mkdtemp(prefix="cz_extra_")
    old = list(P.LORAS_EXTRA_DIRS)
    P.set_loras_extra_dirs([d])
    try:
        yield d
    finally:
        P.LORAS_EXTRA_DIRS = old
        shutil.rmtree(d, ignore_errors=True)


def test_loras_extra_dirs_merge_into_one_list_main_wins():
    with _loras_dir() as main, _extra_dir() as extra:
        open(os.path.join(main, "a.safetensors"), "wb").write(b"m")
        os.makedirs(os.path.join(extra, "sub"))
        open(os.path.join(extra, "sub", "b.safetensors"), "wb").write(b"e")
        open(os.path.join(extra, "a.safetensors"), "wb").write(b"dup")
        assert P.list_loras() == ["a.safetensors", "sub/b.safetensors"]
        assert P.resolve_lora_path("a.safetensors") == os.path.join(main, "a.safetensors")
        assert os.path.normpath(P.resolve_lora_path("sub/b.safetensors")) ==             os.path.join(extra, "sub", "b.safetensors")
        # inconnu -> chemin dans le principal (le caller dit 'not found')
        assert P.resolve_lora_path("zz.safetensors") == os.path.join(main, "zz.safetensors")
        P.set_loras([("sub/b.safetensors", 0.7)])
        assert [(os.path.normpath(p), w) for p, w in P.LORAS] ==             [(os.path.join(extra, "sub", "b.safetensors"), 0.7)]
        P.set_loras([])
        # forme chaine 'a;b' + doublons
        P.set_loras_extra_dirs(f"{extra};{extra};")
        assert P.LORAS_EXTRA_DIRS == [extra]
        # le protocole liste les memes fichiers sans importer cz_pipeline
        old_env = os.environ.get("LORAS_DIR"), os.environ.get("LORAS_EXTRA_DIRS")
        os.environ["LORAS_DIR"], os.environ["LORAS_EXTRA_DIRS"] = main, extra
        try:
            assert cp._list_model_files("loras") == ["a.safetensors", "sub/b.safetensors"]
        finally:
            for k, v in zip(("LORAS_DIR", "LORAS_EXTRA_DIRS"), old_env):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def test_preset_reuses_a_file_already_in_a_lora_library():
    dl = []
    with _loras_dir(), _extra_dir() as extra, _fake_hub(dl):
        # copie Civitai du LoRA Multiple-Angles, sous son nom Civitai
        civ = os.path.join(extra, "Qwen-Edit-2509-Multiple-angles.safetensors")
        open(civ, "wb").write(b"civitai")
        assert EL.resolve("Multiple-Angles") == civ
        assert dl == []                                     # rien telecharge
        P.set_edit_loras([("Multiple-Angles", 1.0)])
        assert P.EDIT_LORAS == [(civ, 1.0)]


def test_speed_lightning_picks_the_revision_and_stacks_after_the_presets():
    dl = []
    with _loras_dir() as main, _extra_dir() as extra, _fake_hub(dl):
        old_model = P.OMNI_MODEL
        try:
            # 2509 8-steps deja dans la bibliotheque -> reutilisee, pas de download
            have = os.path.join(extra, "Qwen-Image-Edit-2509-Lightning-8steps-V1.0-bf16.safetensors")
            open(have, "wb").write(b"l8")
            P.OMNI_MODEL = "D:/models/Qwen-Image-Edit-2509-Q4_K_M.gguf"
            sp = P.set_edit_speed("Lightning 8 steps")
            assert sp["path"] == have and sp["steps"] == 8 and sp["guidance"] == 1.0
            assert dl == []
            # 4 steps absente -> telechargee (2509 car modele 2509)
            sp = P.set_edit_speed("Lightning 4 steps")
            assert dl == [("lightx2v/Qwen-Image-Edit-2509-Lightning",
                           "Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors")]
            assert sp["path"] == os.path.join(main, EL.SUBDIR,
                                              "Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors")
            # modele 2511 -> fichier 2511
            P.OMNI_MODEL = "Qwen/Qwen-Image-Edit-2511"
            sp = P.set_edit_speed("lightning 4 steps")
            assert dl[-1][0] == "lightx2v/Qwen-Image-Edit-2511-Lightning"
            assert sp["steps"] == 4
            # empilement: presets d'abord, LoRA Lightning ensuite, case OFF -> Lightning reste
            pipe = FakePipe()
            P.set_edit_loras([("Photo-to-Anime", 0.9)])
            P._apply_edit_loras(pipe)
            assert pipe.adapters == {"cz_lora_0": "photo-to-anime.safetensors",
                                     "cz_lora_1": os.path.basename(sp["path"])}
            P.set_edit_loras_enabled(False)
            P._apply_edit_loras(pipe)
            assert list(pipe.adapters.values()) == [os.path.basename(sp["path"])]
            # Auto -> profil du modele, sans LoRA
            P.OMNI_MODEL = "Qwen-Rapid-AIO-SFW-v19.safetensors"
            sp = P.set_edit_speed("Auto (model profile)")
            assert sp["path"] is None and sp["guidance"] == 1.0 and sp["steps"] in (4, 8)
            assert P.set_edit_speed("Off") is None and P.EDIT_SPEED is None
            try:
                P.set_edit_speed("Warp 9")
            except KeyError:
                pass
            else:
                raise AssertionError("unknown speed must raise")
        finally:
            P.OMNI_MODEL = old_model
            P.EDIT_SPEED = None
            P.set_edit_loras_enabled(True)


def test_protocol_fast_aliases_and_explicit_steps():
    d = tempfile.mkdtemp(prefix="cz_fast_")
    try:
        src = os.path.join(d, "in.png")
        Image.new("RGB", (64, 64)).save(src)
        with _fake_protocol_pipe() as mod:
            mod.speeds = []
            mod.set_edit_speed = lambda n: mod.speeds.append(n)
            for alias, want in (("lightning-4", "Lightning 4 steps"), ("AUTO", "Auto (model profile)"),
                                ("off", "Off")):
                spec, w = cp.validate_spec({"protocol": 1, "input": src, "prompt": "x",
                                            "fast": alias, "out_dir": d}, op="edit")
                assert spec["fast"] == want
                cp.run_gen(spec, w)
            assert mod.speeds == ["Lightning 4 steps", "Auto (model profile)", "Off"]
            assert "steps_explicit" not in mod.omni_calls[-1]
            try:
                cp.validate_spec({"protocol": 1, "input": src, "prompt": "x",
                                  "fast": "warp"}, op="edit")
            except cp.SpecError as e:
                assert e.code == 2
            else:
                raise AssertionError("bad fast must be a spec error")
            assert "lightning-4" in cp.caps_dict()["edit_fast"]
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"OK {fn.__name__}")
    print(f"All {len(tests)} edit LoRA tests passed.")
