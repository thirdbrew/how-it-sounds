# how-it-sounds

Give it a link or a file and it says how it sounds, with times. It measures pitch, pace, pauses and loudness, and with an audio model on your computer it also describes the voice, the music and the sounds.

## An example

This is the whole report with no model. The clip is made up for this page: a computer voice from macOS reads about repotting a plant, over a soft chord at the start. The pitch of one paragraph was held still on purpose, and the report finds it.

```text
# How it sounds: repotting.wav

0:00 to 0:49. No model was used: everything below is measured.

## The numbers

- **Pitch movement:** 2.5 semitones (39 YouTube videos, 8 in 10 of them between 2.7 and 4.1, middle 3.6)
- **Pace:** 225 words per minute of talking, 5 pauses of half a second or more per minute, a typical phrase lasts 2.5 s, voice in 74% of the time
- **Under the voice:** music, effects and room sit 20 dB below the voice in the middle; almost nothing there 45% of the time
- **Loudness:** -16.4 LUFS, range 4.8 LU

## The voice over time

| Time | Pitch moves | Level | Words/min |
|---|---|---|---|
| 0:00-0:28 | 2.4 | +0 dB | 216 |
| 0:28-0:49 | 2.6 | +0 dB | 229 |

**Flat spots (measured):** 0:20-0:30 (moves 0.1 semitones): "Now look at the roots. Are they wound in a tight circle? Then loosen …"

## Pauses and quiet (measured)

- **Voice stops for 1.5 s or more, 3 times:** 0:18.4 (2.8 s), 0:28.4 (2.0 s), 0:38.6 (3.2 s)
- **Nothing at all plays:** 0:28.4 (2.0 s), 0:38.6 (3.2 s)

## What this can't tell you

- **Whether it really is a voice.** An animal, a siren or a lead instrument can be split off as one, and is then measured like one.
- **A voice buried in music.** Where constant music is more than about 10 dB louder than the voice, the voice can be missed. The report then treats that part as having no voice.
- **What a sound or a piece of music is.** No model listened. The numbers only say where there is sound.
- **Mood, sarcasm, or whether a voice is a real person.** These need a model.
- **Short recordings.** The comparison with 39 videos was measured in 40-second windows. Under that, read it loosely.
- **The words.** They come from Whisper and can be wrong, which moves the pace figure.
- **If it is good.** It tells what is there, not whether a viewer likes it.
```

## Install

You need Python 3.11 or newer, [ffmpeg](https://ffmpeg.org) and [uv](https://docs.astral.sh/uv/). On a Mac: `brew install ffmpeg uv`.

Download or clone this repository. Then, in its folder:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python ".[links,mcp]"
.venv/bin/how-it-sounds talk.mp4
```

Plain `python -m venv` with `pip install ".[links,mcp]"` works too, without uv.

The commands below are written as `how-it-sounds`. Run `source .venv/bin/activate` first, or write `.venv/bin/how-it-sounds`.

| Extra | What it adds |
|---|---|
| `links` | links, through yt-dlp |
| `mcp` | the server for Claude Code and other assistants |
| `timeline` | the tested model pair (Apple Silicon only) |
| `hearing-test` | what the scripts in `hearing_test/` need |
| `dev` | the tests and the linter |

The first run downloads Whisper large-v3-turbo (about 1.6 GB) and the demucs voice splitter (about 80 MB).

**Tested on:** an Apple Silicon Mac with macOS, with no model, with stand-in models and with the tested pair. The hearing test was run again with this package on 2026-12-31. Each model alone scored the same as before, and the two together slightly lower ([details](hearing_test/PASS_MARKS.md)). No other audio model was tried. **Linux and Windows are untested.** So is an Intel Mac. On those, words come from faster-whisper instead of mlx-whisper, and that path has not been run.

### Use

```bash
how-it-sounds LINK_OR_FILE --start 1:20 --end 2:40
how-it-sounds compare take1.wav take2.wav
how-it-sounds ask talk.mp4 "Is the speaker calm or nervous?" calm nervous
how-it-sounds limits
how-it-sounds clear
```

Only download what you are allowed to. A playlist or a feed gives its first item.

If there is no voice in a file, the report says so and leaves out everything about the voice.

`--json` prints everything it found. `--redo` listens again instead of showing the saved answer. `--numbers-only` leaves the model out. One run takes at most 90 minutes of sound.

Numbers can move a little between two runs on the same file. The voice splitter shifts the sound by a random amount each time. Times and counts near a threshold are the ones that change.

## The three levels

1. **Numbers (the default, no audio model).** Pitch movement, pace, pauses, loudness, the level under the voice, flat spots, silences and short sounds. Whisper writes the words and demucs splits the voice off. Nothing here says what a sound is or how a voice feels.
2. **Any local audio model.** You run a model server, and the report adds the mood of the voice, person or computer voice, and a list of sounds and music with rough times. **No model you pick this way has been through the hearing test.**
3. **The tested pair (Apple Silicon only).** The [LAION captioner](https://huggingface.co/laion/timestamped-audio-captioning) writes a timeline of voice, music and sounds. [Realtime1-Mini-Thinker](https://huggingface.co/ggml-org/Realtime1-Mini-Thinker-GGUF) names the short sounds and judges the mood. The scores below belong to this pair only.

## Using your own model

Any server with an OpenAI-style `/v1/chat/completions` that takes `input_audio` parts can work. llama.cpp's `llama-server` with an audio model and its `--mmproj` file is one. vLLM is another. You can start the server yourself, or give how-it-sounds the command and let it do that:

```bash
llama-server -m model.gguf --mmproj mmproj.gguf --host 127.0.0.1 --port 8080
how-it-sounds use http://127.0.0.1:8080
```

```bash
how-it-sounds use http://127.0.0.1:8080 \
  --serve "llama-server -m /full/path/model.gguf --mmproj /full/path/mmproj.gguf --host 127.0.0.1 --port 8080"
```

With `--serve` the server is started when a model is needed and stopped afterwards, so its memory is free between runs. The model is loaded again on every run. A server that already answers at that address is used as it is and left running. The command is saved in the settings file and run without a shell, so `~`, `$HOME` and pipes do not work in it. Give full paths: it is run from whatever folder you are in. Don't put a key in it. Everything the command started is stopped, also when it is a script.

`use` runs a short hearing check and saves the result. It asks 12 questions about sounds it makes itself, such as how many beeps there are, and asks them again with silence as a control. Some models accept sound and ignore it. The check catches that. It is a basic test, not the full one. A model that failed gets a warning on top of every report. `how-it-sounds check` runs it again. `how-it-sounds use none` goes back to numbers only and forgets the server, its command and its key. `--name` picks a model when the server holds several.

Notes on servers:

- It asks for thinking to be off. A server that does not know that field gets the request again without it.
- A server without `logprobs` still works. The written letter is read instead, so percentages only say whether both answer orders agreed. The same goes for a model that puts less than half of its probability on the letters. The report says so.
- `ask` says "no clear answer" when no answer is ahead by 10 points.
- If the server holds another model than the one you saved, the run stops and names both.
- An API key goes in `HOW_IT_SOUNDS_KEY`. It is not passed on to the programs how-it-sounds starts, the `--serve` command included. A key in the settings file is only ever sent to the address saved next to it. `HOW_IT_SOUNDS_URL` and `HOW_IT_SOUNDS_MODEL` override the saved server and model name.
- The server path is tested against a stand-in server in the test suite.

**Your sound stays on your computer.** Every clip is sent to the server inside the request, so an address that is not this computer is refused. Only `localhost` and loopback IP addresses count as this computer. `use URL --allow-remote` allows it, and then your sound goes there. There is no telemetry. Links are fetched without any login or cookies. Models are downloaded from Hugging Face. Each run also asks there whether Whisper and demucs have changed; if you are logged in to Hugging Face, its library adds your token to that. Your sound is never part of it. Once the models are there, `HF_HUB_OFFLINE=1` stops it.

**What it keeps, and where.** Everything stays in two folders that only your user can read.

| Folder | macOS | Linux | Windows |
|---|---|---|---|
| cache | `~/Library/Caches/how-it-sounds` | `~/.cache/how-it-sounds` | `%LOCALAPPDATA%\how-it-sounds\Cache` |
| settings | `~/Library/Application Support/how-it-sounds` | `~/.config/how-it-sounds` | `%APPDATA%\how-it-sounds` |

`HOW_IT_SOUNDS_CACHE_DIR` and `HOW_IT_SOUNDS_CONFIG_DIR` move them. The cache then goes into a folder `how-it-sounds` inside the one you name, and `clear` deletes only there.

The cache holds the sound of links you gave it, every finished report **with the words that were said**, its title and the link or file path, half-done work, and the packed copy of the captioner. The settings hold the server address, the command that starts it, the model name, whether another computer is allowed, the last hearing check, and an API key if you put one there. `how-it-sounds clear` deletes the cache and nothing else. Models from Hugging Face are in that library's own cache. On Windows the folders have your user folder's usual protection.

### The tested pair

You need an Apple Silicon Mac, about 18 GB of download for the captioner plus 11 GB for a packed copy it makes on first use, about 22 GB for the second model, and a llama.cpp build that can run it (b13714 was tested). It was run on a Mac with 48 GB of memory. Less was not tried.

```bash
uv pip install --python .venv/bin/python ".[links,mcp,timeline]"
.venv/bin/hf download laion/timestamped-audio-captioning \
  --revision eb1584d630669a9ed1836525a8aa02293a382aa4
.venv/bin/hf download ggml-org/Realtime1-Mini-Thinker-GGUF \
  Realtime1-Mini-Thinker-Q4_K_M.gguf mmproj-Realtime1-Mini-Thinker-BF16.gguf \
  --revision 06902aba731361f593257b4497de1952aa096f28
```

The last command prints the folder of the two files. Put it in place of `/FOLDER` here:

```bash
how-it-sounds use http://127.0.0.1:8031 --serve "llama-server \
  -m /FOLDER/Realtime1-Mini-Thinker-Q4_K_M.gguf \
  --mmproj /FOLDER/mmproj-Realtime1-Mini-Thinker-BF16.gguf \
  --host 127.0.0.1 --port 8031 -ngl 99 -c 32768 -np 4 --reasoning off"
```

The pair is used when the server's model name contains `Realtime1-Mini-Thinker`, the `timeline` extra is installed and the captioner is downloaded. The captioner runs inside how-it-sounds and is out of memory again before the server starts. **Use `--serve` for the pair.** A server that you leave running stays in memory next to the captioner, and on 48 GB the two together left too little.

The pair's second model has its own licence. Read it before you use the pair for work. See [THIRD_PARTY.md](THIRD_PARTY.md). Built with Fish Audio.

## MCP setup for Claude Code

```bash
claude mcp add --scope user how-it-sounds -- /full/path/to/.venv/bin/how-it-sounds mcp
```

This gives the assistant four tools: `listen`, `compare_takes`, `ask_ears` and `listening_limits`. It uses the server you saved with `use`.

An assistant connected this way can have any sound file you can read analysed, and any web address fetched. If you cancel a call, the programs it started are stopped too. That is not tested on Windows.

## How well the tested pair hears

The pass marks were written before any model ran. The settings were frozen on other clips. Then the test clips were run once per model; the second model was tried after the first missed some marks. Where the table shows two scores, the first is the captioner and the second is Realtime1-Mini-Thinker. The flat pairs were run again on new recordings because the test script had a bug. The energy pairs were asked in both orders in the rerun of 2026-12-31, on the same clips. Much of the data is public, so a model may have seen some of it in training. These numbers were measured with the code this package was made from. The full story, every miss and how to run it on your own model are in [hearing_test/README.md](hearing_test/README.md).

| What | Result | Pass mark | Met | Pure guessing |
|---|---|---|---|---|
| Which of two takes has more energy (40 pairs, both orders) | 40 of 40 | 75% | yes | half |
| Which of two takes is flatter (20 recordings, each against a flattened copy, both orders) | 19 of 20, one undecided | 85% | yes | half |
| The same with the pitch movement only cut to 40% | 20 of 20 | 70% | yes | half |
| Flat or lively, one clip on its own, by ear | 60% and 70% (two models) | 75% | **no** | half |
| Person or computer voice, clips of 4 to 9 s (longer ones are worse, see below) | 39 of 40 | 80% | yes | half |
| Emotion of an actor, same words, 4 choices | 76% and 79% (two models) | 70% | yes, both | 25% |
| Music under a voice, 10 and 16 dB below it | 20 of 20 and 20 of 20 | 90% and 80% | yes |  |
| Music under a voice, 22 dB below it | 11 of 20 (55%) | 70% before anything may be claimed | **no** |  |
| Music in clean speech that has none | 0 of 30 made up | 5% or less | yes |  |
| Sounds in clean speech that has none | 0 of 30 made up | 15% or less | yes |  |
| A sound noticed within 1 second of its real time | 43 of 48 | none set |  |  |
| A laugh named, in time | 19 of 24 (79%) | 80% | **no** |  |
| A door or a knock named, in time (knocks 7 of 11, creaking doors 0 of 13; this split is not in the published files) | 7 of 24 (29%) | 70% | **no** |  |
| A 3-second silence (measured) | 24 of 24, within 0.25 s | 95% | yes |  |
| Trick questions where the words mislead (VoxParadox, 2 or 4 choices) | 43% and 51% (two models); from the words alone 10.5% and 22.5% | 50%, and 15 points over the words | **no** and yes, only just | 28% |
| Sarcasm | 65% and 66%; from the words alone 55% and 58% | 65%, and 10 points over the words | on the line, so not claimed | half |
| Mood of music, alone, 4 choices | 62% and 54% (two models) | 70% | **no** | 25% |
| Mood of music under speech, voice taken out first, 4 choices | 58% and 54% (two models) | none set |  | 25% |
| Mood of music with a voice over it, 4 choices | 25% and 42% (two models) | 60% | **no** | 25% |

## What it can't judge

With the tested pair:

- **Sarcasm.** Right two times in three, hardly better than from the words alone. A (?) marks where a description uses the word.
- **What a sound is.** The time is good, the name is a guess: laughs 8 in 10, knocks 7 in 11, a creaking door never. Details can come from the words rather than the sound.
- **The mood of music.** Whether music plays and when is solid. Its mood, out of four choices where guessing is right 25% of the time, was right 54 to 62% for music alone or with the voice removed, and 25 to 42% with a voice over it. Scary music was almost never called scary.
- **Very quiet music.** More than about 20 dB under the voice it is missed about half the time. In use it has also heard music in a quiet room where there was none; that was not part of the test. The measured level shows both, so a line marked doubtful is probably wrong.
- **Whether a voice is a computer.** The test was 39 of 40 on short clips, but real people are often called a computer: on longer recordings of real readers 4 of 30, and 9 of 24 when the recording had been cut and had sounds added. Those were checked after the test. Take it as a hint, never as proof.
- **The mood of a normal voice.** Tested on actors showing strong feelings (76% and 79%). On everyday talking, take it as a hint.
- **If it is good.** It tells what is there, not whether a viewer likes it.

With another model, no accuracy is known for any of it. With no model, it cannot say what a sound is or how a voice feels.

The pitch comparison is with 39 YouTube videos picked by hand as good examples, not a random sample. It says where your voice sits among them, not whether that is good. The words come from Whisper and can be wrong.

## Licences

The code written for this project is MIT. Some of what is in this repository is not:

- `src/how_it_sounds/engines/moss_audio/` is the MOSS-Audio model code, Apache-2.0. `engines/mlx_net.py` is a port of it to MLX, and in `engines/timeline.py` the captioner's request and the reading of its answer come from its model card and example code. These are Apache-2.0 too.
- `hearing_test/results/realtime1.jsonl` and `pair.jsonl` are outputs of a Fish Audio model and stay under its terms.

It also depends on parts with other licences. Two matter most:

- **praat-parselmouth is GPL-3.0**. If you ship a bundle that contains it, such as an app or a container image, the GPL applies to what you ship. Away from Apple Silicon, PyAV brings x264 and x265 along, which are GPL too.
- **The weights of demucs, the voice splitter, have no clear licence.** Their author says so, and earlier wrote that they are for scientific purposes and for research ([#327](https://github.com/facebookresearch/demucs/issues/327), [#508](https://github.com/facebookresearch/demucs/issues/508)). Every run uses them. Check this before commercial use.

[THIRD_PARTY.md](THIRD_PARTY.md) lists every part and its licence.

## Development

```bash
uv pip install --python .venv/bin/python -e ".[dev,links,mcp]"
.venv/bin/ruff check
.venv/bin/python -m pytest
```

The tests need no model and no network. Many need ffmpeg.
