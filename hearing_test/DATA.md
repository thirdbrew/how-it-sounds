# Data used by the hearing test

No audio is in this repository. `get_data.py` and `get_music.py` download it to `hearing_test/data/`, and `build_clips.py` makes the test clips from it in `hearing_test/clips/`. Both folders stay on your machine.

Licences are as stated on the pages linked, read on 2026-12-31. Check them yourself before any use beyond running this test. Several allow non-commercial or research use only.

| Dataset | Licence as stated | What is downloaded | Used in tests |
|---|---|---|---|
| [RAVDESS](https://zenodo.org/records/1188976), Livingstone and Russo | CC BY-NC-SA 4.0. Commercial licences are sold by the authors. | 336 speech files (neutral, happy, sad, angry; 24 actors), about 140 MB, from the mirror [birgermoell/ravdess](https://huggingface.co/datasets/birgermoell/ravdess) | 1, 1b |
| [LibriSpeech](https://www.openslr.org/12), Panayotov and others | CC BY 4.0 | the clean test split, about 350 MB, from [openslr/librispeech_asr](https://huggingface.co/datasets/openslr/librispeech_asr) | 2, 2 half, 2 single, 2b, 3, 3b, 4, 5 |
| [ESC-50](https://github.com/karolpiczak/ESC-50), Piczak | CC BY-NC; the ESC-10 subset is CC BY. Per-clip attributions are in its LICENSE file. | the whole set, about 770 MB, from the mirror [ashraq/esc50](https://huggingface.co/datasets/ashraq/esc50) (no licence tag; its page repeats the non-commercial terms). Only laughs and door sounds are used. | 4 |
| [MUStARD](https://github.com/soujanyaporia/MUStARD), Castro and others | The repository has an MIT licence file. The audio is cut from TV sitcoms, whose rights belong to others: **we could not confirm that any licence covers the audio.** | 200 lines, about 32 MB, from the mirror [DynamicSuperb/SarcasmDetection_Mustard](https://huggingface.co/datasets/DynamicSuperb/SarcasmDetection_Mustard) (states no licence) | 7 |
| [VoxParadox](https://huggingface.co/datasets/IHP-Lab/VoxParadox), University of Southern California | USC Research License: educational, research and non-profit use; commercial use needs a separate licence. The card says the voices come from commercial text-to-speech services whose terms also apply. | the question list and 260 clips, about 90 MB. In the test set 180 questions have four answers and 20 have two, so guessing gets about 28% | 6 |
| [Music by Kevin MacLeod](https://incompetech.com/music/royalty-free/faq.html) (incompetech.com) | CC BY 4.0, with credit | the first 4 MB of the 32 tracks in `tracks.json`, about 130 MB. That file is the credit list. | 3, 3b |

## Made on your machine

- The computer voices of test 2b are macOS system voices, through `say`. We did not check Apple's terms for reusing their output; the clips are only for your own test run.
- `build_clips.py` runs the demucs model `htdemucs` and `transcribe.py` runs Whisper large-v3 turbo. Both download their weights on first use.

## What the published results contain

`results/` holds ids, scores and picks. It holds no audio, no transcripts and no sitcom lines. For VoxParadox it holds only the id, the task, whether the answer was right and whether it was the misleading one. It holds no question, no answer and no pick.

`results/realtime1.jsonl` and `results/pair.jsonl` were made with Realtime1-Mini-Thinker, so they are outputs under the [Fish Audio Community License](https://huggingface.co/fishaudio/realtime1-mini-thinker/blob/main/LICENSE). **They are not part of the MIT grant of this repository.** That licence does not allow using them to train speech, audio, voice or multimodal models, or foundational generative models. See `THIRD_PARTY.md`.
