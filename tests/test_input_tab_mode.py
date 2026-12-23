"""23/12/2026 (Mike, ported from crispz-moss): the "Input mode" radio only routed
Generate and duplicated the Input Image tabs (the edit tab has its own button). It is
hidden; the mode follows the open tab through the tabs' select event, the img2img tab
and mode share their name; the hidden radio stays for the queue and the XYZ grids."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cz_ui  # noqa: E402

MODE = "Reference (Omni)"


def test_the_mode_follows_the_open_tab():
    import gradio as gr
    demo = cz_ui.build_ui()
    tabs = {b.label: b.visible for b in demo.blocks.values() if isinstance(b, gr.Tab)}
    assert tabs.get(cz_ui.IMG2IMG_MODE) is True and "Upscale or img2img" not in tabs
    radios = [b for b in demo.blocks.values()
              if isinstance(b, gr.Radio) and b.label == "Input mode"]
    assert len(radios) == 1 and radios[0].visible is False
    wired = [d for d in demo.fns.values() if getattr(d, "fn", None) is cz_ui._ui_input_tab_mode]
    assert len(wired) == 1 and all(isinstance(demo.blocks[t[0]], gr.Tabs) and t[1] == "select"
                                   for t in wired[0].targets)
    assert cz_ui._ui_input_tab_mode(gr.SelectData(None, {"value": MODE, "index": 7})) == MODE
    assert cz_ui._ui_input_tab_mode(gr.SelectData(None, {"value": "Describe", "index": 1})) \
        == cz_ui.IMG2IMG_MODE
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cz_ui.py"),
               encoding="utf-8").read()
    assert "or Generate with Input mode" not in src and "set the mode to" not in src


if __name__ == "__main__":
    test_the_mode_follows_the_open_tab()
    print("test_input_tab_mode: OK")
