# The hearing test

Twelve tests of whether an audio model hears how something sounds, not only what is said, with fourteen marks between them. The marks were set before any model was run: see [PASS_MARKS.md](PASS_MARKS.md), which also has the published results and every miss. The data and its licences are in [DATA.md](DATA.md).

The published results belong to two models only: `laion/timestamped-audio-captioning` and Realtime1-Mini-Thinker.

## What you need

- this package installed with its extra: `uv pip install -e '.[hearing-test]'`
- `ffmpeg`
- macOS for test 2b (computer voices). Elsewhere it is left out.
- about 1.5 GB of downloads
- your own model on a server with an OpenAI-style `/v1/chat/completions` that takes `input_audio`

## Run it

One command a step, from the repository root:

```
python hearing_test/get_data.py                 # datasets
python hearing_test/get_music.py                # music
python hearing_test/build_clips.py              # test clips, same every time
python hearing_test/transcribe.py               # words for the control of test 6
python hearing_test/run.py --engine server --url http://127.0.0.1:8080
python hearing_test/score_measure.py            # the silences, measured
python hearing_test/score.py hearing_test/runs/server_test.jsonl hearing_test/runs/silence.jsonl
```

The scorer prints each test, its mark, the result, and MET or MISSED. Practice clips never count. A test without answers is listed as not run, and one with only some of its clips is not judged. The pair tests count pairs: a pair is right when it is right in every order it was asked in, and a tie is wrong. For a single clip, a tie at the top is wrong too. In test 5 an answer with a line that could not be read is not judged as clean. A model that takes only one clip in a message skips the pair tests (1b, 2, 2 half).

`run.py` resumes where it stopped. To start over, delete its file in `runs/`, or give each model its own `--tag`. Score one model at a time: files of two models given together are mixed.

Tune prompts on `--split dev`, never on the test set.

## The timeline engine and the pair (Apple Silicon)

Install the `timeline` extra, then:

```
python hearing_test/run.py --engine timeline
python hearing_test/score.py hearing_test/runs/timeline_test.jsonl hearing_test/runs/silence.jsonl
```

Test 4 with both models together (the server should run Realtime1-Mini-Thinker for the published numbers):

```
python hearing_test/names.py --url http://127.0.0.1:8080 --time-factor 0.865
python hearing_test/score.py hearing_test/runs/pair_test.jsonl
```

These scripts do not start a server that you saved with `--serve`. It must already be running.

0.865 corrects the late times of Realtime1-Mini-Thinker. Leave it out for any other model.

## The published scores

These need no data and no model:

```
python hearing_test/score.py hearing_test/results/captioner*.jsonl hearing_test/results/silence.jsonl
python hearing_test/score.py hearing_test/results/realtime1.jsonl hearing_test/results/silence.jsonl
python hearing_test/score.py hearing_test/results/pair.jsonl
```

Some things differ from the table in PASS_MARKS.md, on purpose:

- For test 4 the table's second column is both models together. `realtime1.jsonl` alone scores its own list of sounds, which is much lower.
- Tests 2 and 2 half print pairs: 19 of 20 with one undecided, and 20 of 20. The table counts answers.
- Test 3b under speech is judged with the voice left in: 25% and 42%. The table shows the score with the voice taken out, which is a control without a mark. It is printed too.
- Test 5 of the first model says that its text was not saved. `run.py` saves it now, so that an empty timeline counts as clean only when the model wrote NONE.

## Not the same on every machine

The computer voices of test 2b depend on the macOS version. In one rebuild a voice came out 17 samples shorter, which also shifted the faint noise added to the clips after it. All other clips were identical.
