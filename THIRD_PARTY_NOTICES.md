# Third-party notices

Wingenta uses Google Magenta RealTime 3 and the Magenta Community PyTorch implementation. The setup script downloads the runtime and model files from their respective upstream repositories.

- **Google Magenta RealTime 3** model files are distributed by Google under CC BY 4.0. [Pinned model card](https://huggingface.co/google/magenta-realtime-3/blob/d432ee581d834114ee99e1b11cca1b1d91f5b61b/README.md)
- **Google Magenta RealTime** supplies the 44 factory presets in `wingenta/data/google-presets.json` and their preview recordings. Wingenta bundles the preset data as provided and converts the previews from M4A to Ogg Vorbis. [Hello A2A preset source](https://github.com/magenta/magenta-realtime/tree/adac8156e32696298a608349cbe8e8232fcef6c1/examples/hello_a2a/presets) · [Upstream Apache 2.0 license](https://github.com/magenta/magenta-realtime/blob/adac8156e32696298a608349cbe8e8232fcef6c1/LICENSE)
- **Magenta Community** supplies the PyTorch MRT3 engine and the MusicCoCa modules. Wingenta’s `wingenta/_community.py` adapts the engine’s model step and CUDA graph setup for session-local sampling and streaming codecs. [Pinned runtime](https://huggingface.co/spaces/magenta-community/magenta-rt3/tree/0996af4c382305798efb99f9a600962ef74dec51) · [Upstream Apache 2.0 license](https://huggingface.co/spaces/magenta-community/magenta-rt3/blob/0996af4c382305798efb99f9a600962ef74dec51/LICENSE)

The [bundled Apache 2.0 license text](wingenta/data/LICENSE-magenta.txt) matches both upstream license files.
