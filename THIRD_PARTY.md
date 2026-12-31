# Third-party parts

The code written for this project is MIT. See `LICENSE`. Everything below belongs to others.

Where each licence was read, all on 2026-12-31:

- Python packages: in the metadata and licence files of the version in brackets, as installed on an
  Apple Silicon Mac. That includes faster-whisper and what it needs, although a Mac like that does
  not use them.
- The codec libraries inside PyAV: in the file lists of all its wheels on PyPI.
- Packages for Linux and Windows were not installed. They can carry other libraries.
- Models and datasets: on their own pages.

This is a list, not legal advice.

## Bundled in this repository

| Part | Where | Licence |
|---|---|---|
| MOSS-Audio model code, as published with `laion/timestamped-audio-captioning` | `src/how_it_sounds/engines/moss_audio/` | Apache-2.0, text in that folder. Unchanged. |
| A port of `modeling_moss_audio.py` to MLX | `src/how_it_sounds/engines/mlx_net.py` | Apache-2.0, same text. Modified: rewritten for MLX. |
| The request the captioner gets, and the reading of its answer: from the model card and `pipeline_tac.py` of `laion/timestamped-audio-captioning`, changed | `ANNOTATE`, `EVENT`, `parse` and the text in `timeline`, in `src/how_it_sounds/engines/timeline.py` | Apache-2.0, same text |
| Scores and picks of Realtime1-Mini-Thinker | `hearing_test/results/realtime1.jsonl` and `pair.jsonl` | **Not MIT.** Outputs of a Fish Audio model, under the limits in its licence, see below. |

MOSS-Audio is by the OpenMOSS team. LAION published the fine-tuned model and its code. Neither
publishes a NOTICE file.

The pitch comparison (2.74, 3.62, 4.14 semitones, 39 videos) is three figures measured by the
authors on 39 YouTube videos picked by hand as good examples, not a random sample. No video, audio or video id is included.

## praat-parselmouth is GPL-3.0

`praat-parselmouth` (0.4.7, GPL-3.0 or later) measures pitch. It contains Praat.

- Installing it with pip next to this MIT code is your own combination on your own computer.
- If you **ship** something that contains it (an app, an installer, a frozen executable, a
  container image), you are distributing a GPL work. The GPL then applies to what you ship: you
  have to pass it on under GPL-3.0 terms and offer the source. The MIT licence of this code allows
  that, but you cannot ship such a bundle as closed software.
- A bundle for anything but Apple Silicon most likely holds PyAV as well. Its x264 and x265 are
  GPL-2.0 or later, so the same goes for them.
- To avoid this you would have to replace the pitch measurement. The numbers would change.

## Python packages that are installed with it

| Package | Licence | Notes |
|---|---|---|
| numpy (2.5.5) | BSD-3-Clause and others (0BSD, MIT, Zlib, CC0) | |
| soundfile (0.14.0) | BSD-3-Clause | Its wheels carry libsndfile, LGPL-2.1. |
| praat-parselmouth (0.4.7) | **GPL-3.0 or later** | See above. |
| demucs (4.1.0) | MIT | The weights are separate, see below. |
| lameenc (1.9.0, needed by demucs) | **LGPL-3.0 or later** | |
| julius (0.2.8), einops (0.8.2), PyYAML (6.0.5) | MIT | needed by demucs |
| sphn (0.2.2, needed by demucs) | Apache-2.0 | |
| torch (2.16.0) | BSD-3-Clause, Apache-2.0 and others | See its `licenses` folder. |
| huggingface-hub (0.36.2), safetensors (0.8.0), tokenizers (0.22.2) | Apache-2.0 | |
| tqdm (4.70.2) | MPL-2.0 and MIT | |
| certifi | MPL-2.0 | |
| mlx-whisper (0.4.3), mlx (0.33.0) | MIT | Apple Silicon |
| numba (0.68.1), llvmlite (0.50.0) | BSD; llvmlite also Apache-2.0 with LLVM exception | Apple Silicon |
| tiktoken (0.14.0), more-itertools (11.2.1) | MIT | Apple Silicon |
| faster-whisper (1.2.1), ctranslate2 (4.9.5), onnxruntime (1.32.0) | MIT | other platforms |
| av (PyAV, 19.1.0, needed by faster-whisper) | BSD-3-Clause | Its wheels carry FFmpeg and codec libraries with their own licences. **On every platform they include x265, and on all but 32-bit ARM Linux x264. Both are GPL.** |

Optional extras:

| Package | Extra | Licence |
|---|---|---|
| yt-dlp (2026.12.12) | `links` | Unlicense |
| mcp (1.30.0) | `mcp` | MIT |
| transformers (4.57.1) | `timeline` | Apache-2.0 |
| torchaudio (2.11.1) | `timeline` | BSD |
| scipy (1.18.1) | `hearing-test` | BSD-3-Clause |
| pyarrow (27.0.0) | `hearing-test` | Apache-2.0 |
| pytest (9.2.0), ruff (0.17.8) | `dev` | MIT |
| hatchling (1.33.0) | build only | MIT |

These packages pull in others of their own. Check your environment before you ship a bundle.

## Programs you install yourself

| Program | Licence |
|---|---|
| ffmpeg and ffprobe | LGPL-2.1 or later, or GPL, depending on how your copy was built |
| llama.cpp (`llama-server`), if you use it | MIT |

## Models, downloaded separately

None of these are in this repository.

| Model | Used for | Licence |
|---|---|---|
| `openai/whisper-large-v3-turbo`, as `mlx-community/whisper-large-v3-turbo` | words, Apple Silicon | MIT for OpenAI's model. The MLX conversion's page states none. |
| `openai/whisper-large-v3-turbo`, as `mobiuslabsgmbh/faster-whisper-large-v3-turbo` | words, elsewhere | MIT |
| HTDemucs (`adefossez/HTDemucs`) | splitting off the voice | The Demucs code is MIT. The weights are not covered by that. **Their author writes that [their licence is not clear](https://github.com/adefossez/demucs#license)**, and earlier that they are "provided only for scientific purposes" ([#327](https://github.com/facebookresearch/demucs/issues/327)) and for research ([#508](https://github.com/facebookresearch/demucs/issues/508)). Check this before commercial use. |
| `laion/timestamped-audio-captioning` | the tested pair | Apache-2.0 |
| Realtime1-Mini-Thinker (`ggml-org/Realtime1-Mini-Thinker-GGUF`, from `fishaudio/realtime1-mini-thinker`) | the tested pair | Fish Audio Community License 1.1, see below |

### Realtime1-Mini-Thinker

The [licence](https://huggingface.co/fishaudio/realtime1-mini-thinker/blob/main/LICENSE) is not an
open-source licence. In short, and read the real text:

- Commercial use is allowed only while your annual revenue is under 500,000 US dollars.
- It gives no right to offer a hosted service.
- The model **and its outputs** may not be used to create, train, distill or improve any foundational
  generative AI model, or any speech, audio, voice or multimodal model that understands, reasons,
  detects turns or generates. Fish Audio's own models and what is derived from them are excepted, and
  so is training a model only to detect synthetic audio, check watermarks or prevent spoofing.
- So a report made with the tested pair, and the two result files named at the top, may not be used
  to train such a model.
- If you distribute it, or a product that uses it, you must keep its notice and show
  "Built with Fish Audio".
- No imitating the voice of a real person without consent, and no impersonation or deception.

## Test data

The scripts in `hearing_test/` download public datasets. Their licences are in
`hearing_test/DATA.md`.
