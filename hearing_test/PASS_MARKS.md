# Pass marks, written before any model was run

Written 2026-12-25, before the first model had finished downloading.

The marks were committed to git before the results, in the private repository this test comes from. The public repository starts with a fresh history, so it cannot prove that order. You have our word for it, and every miss below.

File names in the history below are those of that time: `fast.py` is now `src/how_it_sounds/engines/timeline.py`, and `measure.py` is `src/how_it_sounds/measure.py`.

## Rules

- Two ways to ask are tried per model where it can do both: its own timeline ("write down what you hear, with times") and a direct question with fixed choices. Each way is scored alone. The tool uses only a way that passed.
- Prompts and settings are chosen on a small practice set (other actors, speakers and sounds than the test set). Then they are frozen and the test set is run once.
- If something has to change after a test-set run, that test gets a new set of clips and this file says so.
- Choice questions: the order of the answers is shuffled per item. Pairs are run in both orders.
- Where the words could give the answer away, the same question is also asked with only the transcript.
- A mark that is missed is missed. The tool then says it can't judge that.

## Marks

| Test | Clips | Pass mark | Pure guessing |
|---|---|---|---|
| 1. Same words, other emotion. RAVDESS, actors 5-24, angry / happy / sad / neutral, strong version (neutral has only one) | 80 | 70% right, and no emotion under 50% | 25% |
| 1b. Energy. Same actor, sentence and emotion, normal against strong, both set to the same loudness. "Which has more energy?" | 40 pairs | 75% | 50% |
| 2. Flat. A recording against the same one with its pitch flattened in Praat. Both go through Praat, so its artifacts can't give it away | 20 recordings, both orders | 85%, and 75% in each order | 50% |
| 2 half. Pitch movement cut to 40% instead of zero | 20 recordings, both orders | 70% | 50% |
| 2 single. One clip at a time: flat or lively? | 40 | 75% (mean of both kinds) | 50% |
| 2b. Robotic. A person against a computer voice saying the same words, one clip at a time | 20 + 20 | 80% (mean of both kinds) | 50% |
| 3. Music under speech at 10, 16 and 22 dB below the voice, and none | 20 speech clips x 4 | 90% found at 10 dB, 80% at 16 dB, false alarms on 10% or less. At 22 dB the tool may claim something only from 70% up | |
| 3b. Mood of the music, 4 choices, against the maker's own label | 24 tracks | 70% alone, 60% with speech 16 dB over it | 25% |
| 4. Laugh, door and a 3.0 s silence at known times in 25-30 s of speech. Right = named, and the start within 1.0 s | 24 clips | laugh 80%, door 70%. Silence is left to measurement: 95%, within 0.25 s. What the model says about it is reported | |
| 5. Clean speech, nothing added | 30 clips | music made up in 5% or less, a sound made up in 15% or less (breaths and mouth sounds don't count) | |
| 6. VoxParadox, words that mislead, 20 from each of its 10 tasks | 200 | 50% right, and 15 points over the transcript alone | about 25% |
| 7. Sarcasm, MUStARD sitcom lines, half sarcastic | 120 | 65%, and 10 points over the transcript alone | 50% |

Words that count in test 4 and 5: laugh = laugh, chuckl, giggl, cackl, guffaw, titter. Door = door, knock, creak, squeak, hinge.
Breaths and mouth = breath, inhal, exhal, sigh, lip, mouth, tongue, swallow, sniff, saliva, throat, gasp.

## What decides

- Tests 1 to 6 are the core set. 1b, 2b, 3b and 7 are added to cover energy, robotic voices, mood and sarcasm.
- A tool is built for whatever passes. If none of tests 1 to 6 passes on any model, stop and report the closest.
- The third model (Realtime1-Mini-Thinker) is tried only if the first two leave one of tests 1 to 6 unpassed.
- Known weakness: RAVDESS, LibriSpeech, ESC-50 and MUStARD are public, so a model may have trained on them. Tests 2, 3, 4 and 6 are built from altered or adversarial audio and are harder to have memorized.

## Changes

- 2026-12-25, before any test-set run: in test 4 the quiet edges of the speech pieces are now cut before the silence goes in. LibriSpeech pieces end in up to 0.6 s of room tone, so the quiet really started earlier than the time written down. Seen on the practice set by the measuring script, not by a model.

## Settings, frozen on the practice set before any test-set run

- Engine: fast.py (MLX, language half in 8 bits). On 58 practice questions it picked the same answer as the makers' own code 56 times; with the original weights 58 times.
- Model for the test set: LAION's captioner. The second model (MOSS-Audio-8B-Instruct) was clearly worse on the practice set: 50% on emotion, 50% on flat pairs (it always took clip 2), 25% on VoxParadox. It is not run on the test set.
- Timeline way: tests 3, 4 and 5.
- Direct question way: tests 1, 1b, 2, 2 half, 2 single, 2b, 3b, 6 and 7. Every question is asked twice with the answers in both orders, and pairs also with the clips swapped, and the probabilities are averaged. So a liking for "A" or for the second clip cancels out. For pairs this makes "each order" the same number, and test 2 counts as 20 pairs, not 40 answers.
- 3b under speech: also asked on the no-vocals part from demucs. Test 7 and three tasks of test 6: also asked with the clip cut into 0.28 s pieces and shuffled, as a second control. Neither control has a mark.
- Measurement alone: the silence in test 4, with measure.py as committed here.
- If one of tests 1 to 6 is missed, the third model gets the same practice and test clips.
- 2026-12-25, during the test-set run: the runner had a bug. It swapped the clips of a pair only when the whole batch held pairs, so 22 of the 40 answers in test 2 (and part of 1b and 2 half) were given in one order only, not both as frozen above. Seen in the scores (every miss was "first"). The runner now batches pairs apart. Following the rule above, tests 2 and 2 half count on a fresh set of 20 other recordings (split "test2", more_pairs.py), run once. The flawed run stays in the results and is reported.

## Settings for the third model, frozen before its test-set run

The first model missed tests 2 single, 3b, 4 (names of sounds) and 6 on the test set, so the third model runs, as written under "What decides". Only the tests the first one missed or barely met, plus 1 and 5.

- Realtime1-Mini-Thinker, ggml-org's Q4_K_M file at commit 06902aba731361f593257b4497de1952aa096f28, in llama.cpp b13714, no thinking, temperature 0.
- Direct question, answers in both orders: tests 1, 2 single, 3b (whole clip, and the part without the voice), 6, 7. Transcript-only for 6 and 7.
- Test 4, two models together (names.py): the first model notices a sound and its time, the third names it from a cut of that moment with 0.3 s around it. A sound that only the third lists is added at 0.865 times the time it says, because its times run late by that much on all five practice clips.
- Test 5: its own list of sounds. Any line that isn't silence, speech or a mouth sound counts as made up.
- Practice results: 1: 94%, 2 single 67%, 3b 75% and 75%, laugh 5/5, door 2/5, clean speech 6/6 "nothing", 6: 58% against 23% from the words, 7: 58%.

## Results on the test set (2026-12-25, each run once)

First = laion/timestamped-audio-captioning. Second = Realtime1-Mini-Thinker. MOSS-Audio-8B-Instruct was dropped after the practice set. **Bold** = met its mark.

| Test | Mark | First | Second | Words only |
|---|---|---|---|---|
| 1. Emotion, same words | 70%, none under 50% | **76%** (sad 50%) | **79%** (lowest 65%) | 25% by definition |
| 1b. Energy, pairs | 75% | **100%** (40 of 40) | not run | 50% |
| 2. Flat against real, pairs | 85% | **98%** (39 of 40, fresh set) | not run | 50% |
| 2 half. Pitch movement cut to 40% | 70% | **100%** (40 of 40, fresh set) | not run | 50% |
| 2 single. Flat or lively, one clip | 75% | 60% | 70% | 50% |
| 2b. Person or computer voice | 80% | **98%** | not run | 50% |
| 3. Music under speech | 90% at 10 dB, 80% at 16 dB, false alarms to 10% | **100%, 100%, none in 20**; 55% at 22 dB, so nothing may be claimed there | not run | |
| 3b. Mood of the music | 70% alone, 60% under speech | 62%, 58% | 54%, 54% | 25% |
| 4. Laugh named in time | 80% | 62% | 79% (19 of 24), both together | |
| 4. Door named in time | 70% | 25% | 29%, both together | |
| 4. Silence, by measurement | 95% within 0.25 s | **100%** (24 of 24) | | |
| 5. Clean speech, sounds made up | music to 5%, sounds to 15% | **0 of 30, 0 of 30** | **0 of 30** | |
| 6. VoxParadox | 50%, and 15 points over the words | 43% (words 10%) | **51%** (words 22%) | |
| 7. Sarcasm | 65%, and 10 points over the words | 65.0% (words 55%) | 65.8% (words 58%) | |

- Test 2 before the runner was fixed: 80%, 2 half 75% (see Changes).
- Test 4, both together: some sound was noticed within 1 s of the right time in 43 of 48 cases. The time is good, the name is the weak part.
- Test 6: the second model's 51% has a margin of about 7 points either way. It is good at emotion (70%), gender (90%) and counting speakers (90%), poor at speed, loudness and pitch range (20 to 30%), which the tool measures instead.
- Test 7: the first model lands exactly on the mark, with a margin of 11 points either way on the lead over the words. The second misses it. Two tries and one on the line is not proof, so the tool doesn't judge sarcasm.

## Note added at publication

The second figure in row 3b (58% and 54%, "under speech") is the score on the part of the clip with the voice taken out. The settings above call that a control without a mark. Asked with the whole clip, voice and music together, the scores were 25% (first) and 42% (second). The mark of 60% is missed on either reading. `score.py` prints both.

## Notes of 2026-12-31, after a review

Nothing above was changed. These notes correct it.

- **Test 6, guessing.** The table says about 25%. Not all questions have four answers: 20 of the 200 have two. Guessing gets about 28%.
- **Tests 2 and 2 half, counting.** The table counts answers: 39 of 40 and 40 of 40. Both orders of a pair were averaged into one, so there are 20 pairs, as the settings above say. Counted that way test 2 is 19 of 20 with one pair undecided, and 2 half is 20 of 20. In the undecided pair both clips got exactly 50%, and the scorer had given it to the first clip. A tie now counts as wrong. Both marks are still met.
- **The first set of tests 2 and 2 half**, asked before the runner was fixed: 80% and 75% of the answers. Counted as pairs that are right in both orders it is 12 of 20 and 10 of 20.
- **Test 1b.** All 40 of its pairs were asked in one order only, because of the same bug; "part of 1b" above is wrong. The rows in `results/` are those answers. The 40 of 40 in both orders comes from the rerun below.
- **Test 3b, "the maker's own label".** The label is ours, made from the maker's tags. The composer gives each track several "feel" tags. We grouped them into four moods, as written in `get_music.py`.
- **Test 4, doors.** The split into knocks (7 of 11) and creaking doors (0 of 13) comes from our own list of clips. The files in `results/` do not say which door sound a clip has, so it cannot be checked from them.
- **Test 6, pitch.** The weak task is pitch range (20%). On comparing pitch the second model got 55%.
- **Test 5.** An answer that is neither "nothing" nor a list with times is no longer counted as clean. All 30 published answers could be read, so the result is the same.
- **Test 6, files.** The picks and the right answers were taken out of the published rows. The scores come out the same without them.
- **Test 3b, under speech.** The mark is now judged on the whole clip, voice and music together: 25% and 42%. The 58% and 54% with the voice taken out belong to a control, for which the settings above set no mark. The mark of 60% is missed either way.
- **Test 5, reading.** An answer is no longer clean if any line of it could not be read. The first model's own text was not saved in these runs, so an empty timeline is taken as clean there, and `score.py` says so.
- **Test 4, words.** A laugh or a knock now counts before the filter for speech, so "non-speech laughter" is a laugh. The words count from the start of a word, and not where a line says "no". In the second model's own list one more sound that is not there is counted. No score in the table moves.
- **Ties on a single clip** are wrong from now on, as they are for pairs. The published rows were graded before that. One answer of the first model to test 7 is a tie that fell on the right side: without it the score is 64.2%, under the mark of 65%. In the rerun below no right answer was a tie. The tool makes no claim about sarcasm.

## Rerun of 2026-12-31 with this package

Both models were asked again, on the same clips, with the code in this repository. This checks the package and the published figures. It is not new evidence about how well the models hear, because the clips are the same. The answers in `results/` are still those of the first run.

- **First model:** every score in the table came out the same. Test 1b was now asked in both orders for all pairs: 40 of 40. The first set of tests 2 and 2 half, asked with the fixed runner, gives 20 of 20 and 20 of 20 pairs.
- **Second model:** every score in the table came out the same. Asked for the first time, without a claim: 1b 40 of 40; 2b 90%; music under speech 60% at 10 dB and 40% at 16 dB, a miss; test 2 15 of 20 pairs, a miss; 2 half 15 of 20 pairs, met.
- **Both together (test 4):** slightly lower. Laughs 18 of 24 (was 19), doors 6 of 24 (was 7), some sound noticed in time 41 of 48 (was 43). Both marks are missed either way. The second model does not answer exactly alike each time: 3 of its 24 lists were worded differently than in the first run.

**Real people called a computer.** Not part of the test, and looked at only because a report got it wrong. The question of test 2b was put to the first model for all 54 test clips of tests 4 and 5, which are all real readers. At the 70% from which a report mentions it, 4 of the 30 unbroken recordings (18 to 32 s) and 9 of the 24 joined ones with sounds added were called a computer voice. Test 2b used clips of 4 to 9 s and had 1 of 40 wrong. So its mark is met, but in use the answer is only a hint.
