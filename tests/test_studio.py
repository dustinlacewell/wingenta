"""Factory styles and the terminal controls that apply them."""

from dataclasses import replace
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from textual.widgets import ContentSwitcher, Input, RadioButton, RadioSet, Select, Static, TabbedContent

from wingenta._slider import Slider
from wingenta.inference import Controls
from wingenta.studio import StudioApp
from wingenta.studio_engine import MirrorMode, StudioSession, StudioSettings, factory_presets, read_user_presets


class StudioTests(unittest.IsolatedAsyncioTestCase):
    def test_factory_tokens_roles_and_previews(self):
        presets = factory_presets()
        self.assertEqual(len(presets), 44)
        self.assertIsNone(presets["hypernormality"].role)
        self.assertEqual(presets["bass_drums_other_043"].role, "bass+drums+other")
        preview_dir = files("wingenta").joinpath("data", "previews")
        self.assertEqual({preview.name for preview in preview_dir.iterdir() if preview.name.endswith(".ogg")},
                         {f"{preset}.ogg" for preset in presets})

        settings = StudioSettings(Controls(style_resolution=12), preset="bass_drums_023")
        session = StudioSession(None, presets, lambda: settings, lambda *args: None)
        session.style = session._prepare_style(settings.source)
        expected = (646, 985, 132, 124, 52, 557, 547, 429, 43, 708, 685, 7)
        self.assertEqual(session._controls(settings).style, expected)
        less_detail = replace(settings, controls=replace(settings.controls, style_resolution=4), variant=100)
        self.assertEqual(session._controls(less_detail).style, (646, 61, 232, 224) + (-1,) * 8)

    async def test_keyboard_presets_and_midi_mapping(self):
        args = SimpleNamespace(prompt="sparse piano", role="other", temperature=1.0, top_k=30,
                               cfg_style=1.4, cfg_audio=1.2, cfg_role=3.6, coherence=0.95,
                               input_device=None, output_device=None)
        with TemporaryDirectory() as folder:
            data = Path(folder)
            app = StudioApp(args, data)
            with patch("wingenta.studio.wasapi_options", return_value=[]), patch("rtmidi.MidiIn", return_value=MagicMock()):
                async with app.run_test(size=(100, 30)) as pilot:
                    await pilot.pause(0.1)
                    app.query_one("#factory", Select).value = "bass_drums_023"
                    await pilot.pause(0.1)
                    self.assertEqual(app.settings.controls.role, "bass+drums")
                    await pilot.press("f7", "f8")
                    self.assertEqual(app.settings.controls.cfg_audio, 1.3)
                    self.assertEqual(app.query_one("#cfg_audio", Slider).value, 1.3)
                    self.assertTrue(app.settings.mirror)
                    self.assertEqual(app.query_one("#mirror-mode", RadioSet).pressed_button.id, "mirror-live")
                    self.assertIn("follows the captured phrase", app.query_one("#cfg_audio", Slider).tooltip)

                    app.query_one("#preset-name", Input).value = "Funk session"
                    app._save_preset()
                    preset = read_user_presets(app.user_file)["Funk session"]
                    self.assertEqual(preset, app.settings)

                    app.midi_learn = "cfg_audio"
                    app._midi_message(([0xB0, 42, 127], 0.0), None)
                    await pilot.pause(0.1)
                    self.assertEqual(app.midi_bindings, {"1:42": "cfg_audio"})
                    self.assertEqual(app.settings.controls.cfg_audio, 2)
                    self.assertEqual(app.query_one("#cfg_audio", Slider).value, 2)

                    app.query_one("#prompt", Input).value = "quiet guitar"
                    app._set_style("prompt")
                    self.assertEqual(app.settings.source[:2], ("text", "quiet guitar"))
                    app.query_one("#user-presets", Select).value = Select.NULL
                    await pilot.pause(0.1)
                    app.query_one("#user-presets", Select).value = "Funk session"
                    await pilot.pause(0.1)
                    self.assertEqual(replace(app.settings, style_revision=0), preset)
                    self.assertEqual(app.query_one("#cfg_audio", Slider).value, 1.3)

                    self.assertEqual(app.query_one(ContentSwitcher).current, "dashboard")
                    self.assertIsInstance(app.query_one("#style_resolution"), Select)
                    await pilot.pause(0.1)
                    coherence = app.query_one("#coherence", Slider)
                    coherence.focus()
                    await pilot.press("left")
                    self.assertEqual(app.settings.controls.coherence, 0.94)
                    await pilot.press("home", "pageup")
                    self.assertEqual(app.settings.controls.coherence, 0.1)
                    await pilot.press("r")
                    self.assertEqual(app.settings.controls.coherence, 0.95)

                    top_k = app.query_one("#top_k", Slider)
                    await pilot.mouse_down(top_k, offset=(top_k.gutter.left, 1))
                    await pilot.pause(0.1)
                    self.assertEqual(app.settings.controls.top_k, 1)
                    endpoint = (top_k.gutter.left + top_k.content_size.width - 1, 1)
                    await pilot.hover(top_k, offset=endpoint)
                    await pilot.pause(0.1)
                    self.assertEqual(app.settings.controls.top_k, 1024)
                    await pilot.mouse_up(top_k, offset=endpoint)
                    self.assertIsNone(app.mouse_captured)
                    await pilot.press("left")
                    self.assertEqual(app.settings.controls.top_k, 1023)
                    await pilot.press("f2")
                    self.assertEqual(app.query_one(ContentSwitcher).current, "technical")
                    app.query_one(TabbedContent).active = "generation"
                    await pilot.pause(0.1)
                    await pilot.press("escape")
                    self.assertEqual(app.query_one(ContentSwitcher).current, "dashboard")

    async def test_studio_restores_named_devices_and_performance_choices(self):
        args = SimpleNamespace(input_device=None, output_device=None)
        with TemporaryDirectory() as folder:
            path = Path(folder)
            midi = MagicMock()
            midi.get_ports.return_value = ["Knobs"]
            midi.is_port_open.return_value = False
            with patch("rtmidi.MidiIn", return_value=midi), patch("wingenta.studio.wasapi_options") as endpoints:
                endpoints.side_effect = [[("Source [9]", "9")], [("Speakers [12]", "12")]]
                original = StudioApp(args, path)
                async with original.run_test(size=(100, 30)) as pilot:
                    await pilot.pause(0.15)
                    original.query_one("#mic-device", Select).value = "9"
                    original.query_one("#out-device", Select).value = "12"
                    original.query_one("#mirror-wait", RadioButton).value = True
                    original.query_one("#style_resolution", Select).value = 8
                    original.query_one("#hold_seconds", Slider).focus()
                    await pilot.press("right", "right")
                    self.assertEqual(original.settings.mix.hold_seconds, 4.0)
                    original.query_one("#midi-port", Select).value = 0
                    original.query_one("#midi-target", Select).value = "gain"
                    await pilot.pause(0.15)
                    original.query_one("#prompt", Input).value = "brushed drums"
                    original._set_style("prompt")
                    await pilot.pause(0.15)
                    original.query_one("#prompt", Input).value = "unfinished idea"
                    await pilot.pause(0.15)
                    await pilot.press("ctrl+q")

                endpoints.side_effect = [[("Source [13]", "13")], [("Speakers [16]", "16")]]
                restored = StudioApp(args, path)
                async with restored.run_test(size=(100, 30)) as pilot:
                    await pilot.pause(0.15)
                    self.assertEqual(restored._devices(), ("13", "16"))
                    self.assertEqual(restored.settings.mirror_mode, MirrorMode.WAIT)
                    self.assertEqual(restored.settings.controls.style_resolution, 8)
                    self.assertEqual(restored.settings.mix.hold_seconds, 4.0)
                    self.assertEqual(restored.query_one("#hold_seconds", Slider).value, 4.0)
                    self.assertEqual(restored.settings.controls.prompt, "brushed drums")
                    self.assertEqual(restored.query_one("#prompt", Input).value, "unfinished idea")
                    self.assertEqual(restored.query_one("#midi-target", Select).value, "gain")
                    self.assertEqual(restored.query_one("#midi-port", Select).value, 0)
                    self.assertEqual(restored.phase, "idle")
                    await pilot.press("f8")
                    self.assertEqual(restored.settings.mirror_mode, MirrorMode.OFF)
                    await pilot.press("f8")
                    self.assertEqual(restored.settings.mirror_mode, MirrorMode.WAIT)
                    self.assertEqual(restored.query_one("#mirror-mode", RadioSet).pressed_button.id, "mirror-wait")
                    self.assertIs(restored.query_one("#audio #mic-device"), restored.query_one("#mic-device"))

    async def test_timing_metrics_are_in_the_bottom_status_bar(self):
        with (TemporaryDirectory() as folder, patch("wingenta.studio.wasapi_options", return_value=[]),
              patch("rtmidi.MidiIn", return_value=MagicMock())):
            app = StudioApp(SimpleNamespace(input_device=None, output_device=None), Path(folder))
            async with app.run_test(size=(80, 24)) as pilot:
                app._meters(dict(mic=0.1, output=0.05, mean=41.0, p95=49.4, missed_ms=160,
                                 capture_drops=3, late_frames=1, output_drops=0, drops=4, device_errors=0))
                await pilot.pause(0.1)
                self.assertEqual(str(app.query_one("#inference-stat", Static).render()), "◷ 41.0/49.4 ms")
                self.assertTrue(app.query_one("#missed-stat").has_class("alert"))
                self.assertLess(app.query_one("#telemetry").region.y, app.screen.size.height)
                self.assertGreater(app.query_one("#telemetry").region.y, app.query_one("#workspace").region.y)

                for key in ("cfg_audio", "cfg_style", "cfg_role", "coherence", "temperature", "top_k",
                            "hold_seconds", "gain", "coarse_style", "fine_style"):
                    control = app.query_one(f"#dashboard #{key}", Slider)
                    self.assertLessEqual(control.region.bottom, app.query_one("#telemetry").region.y)
                radios = app.query_one("#mirror-mode", RadioSet)
                self.assertLess(app.query_one("#mirror-label").region.right, radios.region.x)
                self.assertEqual(radios.region.width, sum(button.region.width for button in radios.query(RadioButton)))
                self.assertLessEqual(radios.region.right, app.query_one("#mirror-row").region.right)
                await pilot.click("#mirror-wait", offset=(7, 0))
                self.assertEqual(app.settings.mirror_mode, MirrorMode.WAIT)
                self.assertLessEqual(app.query_one("#user-presets").region.bottom, app.query_one("#telemetry").region.y)
