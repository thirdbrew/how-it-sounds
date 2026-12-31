"""Reading "time - what" lists, in the many ways models write them."""

import pytest

from how_it_sounds import lists


@pytest.mark.parametrize(
    ("line", "seconds"),
    [
        ("3.5s - a door", 3.5),
        ("- 3.5: a door", 3.5),
        ("3.5 – a door.", 3.5),
        ("3.5-a door", 3.5),
        ("1. 3.5 seconds: a door", 3.5),
        ("1. 0:03 - a door", 3),
        ("2) 3 - a door", 3),
        ("[3.5] a door", 3.5),
        ("(3.5 s) a door", 3.5),
        ("**0:03** - a door", 3),
        ("**0:03 - a door**", 3),
        ("1. **0:03** - a door", 3),
        ("**3.5s**: a door", 3.5),
        ("- **3.5s** - a door", 3.5),
        ("* 3.5s – a door", 3.5),
        ("0:03 - a door", 3),
        ("0:03 a door", 3),
        ("1:05.5 a door", 65.5),
        ("00:00:03 - a door", 3),
        ("1:02:03 - a door", 3723),
        ("At 4 seconds, a door", 4),
        ("Around 4 s: a door", 4),
        ("~4s: a door", 4),
        ("3.5 seconds a door", 3.5),
        ("3.0 - 4.5 s: a door", 3),
        ("3.0s-4.5s - a door", 3),
        ("0:03 to 0:05: a door", 3),
        ("[0:03 - 0:05] a door", 3),
        ("| 3.5 | a door |", 3.5),
        ("a door (3.5 s)", 3.5),
        ("a door (0:03)", 3),
        ("a door (3.5 s - 4.5 s)", 3.5),
        ("a door - 3.5 s", 3.5),
        ("a door at 0:03", 3),
        ("1) a door - 3.5 s", 3.5),
        ("1: a door at 5 s", 5),
        ("1: a door (5 s)", 5),
        ("(1) a door at 5 s", 5),
        ("[1] a door at 5 s", 5),
        ("[3] a door at 9 s", 9),
        ("1 - a door (5 s)", 5),
        ("1 - 0:03 - a door", 3),
        ("1 - a door", 1),
        ("(3) a door", 3),
        ("12 - 14 - a door", 12),
        ("0:03 - 0:05 a door", 3),
        ("1. 0:03 - 0:05 a door", 3),
        ("00:03 --> 00:05 a door", 3),
        ("00:00:03.5 - a door", 3.5),
        ("1 | a door | 3.5 s", 3.5),
        ("3.5, a door", 3.5),
        ("a door, 3 s", 3),
    ],
)
def test_one_line(line, seconds):
    assert lists.timed_lines(line) == [(seconds, "a door")]


@pytest.mark.parametrize(
    "line",
    [
        "",
        "a door",
        "1. a door",
        "1) a door",
        "2 dogs bark",
        "3 seconds of silence",
        "10-second tone",
        "a beep of 440 Hz",
        "Here are the 3 sounds:",
        "| Time | Sound |",
        "|---|---|",
        "Music starts at 3 seconds, then a dog barks.",
        "3,5 s - a door",
        "a door (3,5 s)",
        "0:75 - a door",
        "0:3 - a door",
        "a door at 0:75 s",
        "Total length: 30 seconds",
        "The clip lasts: 28 seconds",
        "30.0 - end",
        "Sound at 3 s",
        "2 seconds later, a door closes",
        "2 s, later a door closes",
        "4 seconds after the music starts, a door",
        "30 seconds in total",
        "3 seconds long, a tone",
        "5.2 second beep",
        "10:15 is spoken",
        "2-3 knocks: door",
        "3.5-4.5 a door",
        "2, maybe 3 dogs bark",
        "3.5 s a door, 7 s a bell",
        "At 3.5 s a door closes, at 7 s a bell rings",
        "| 1 | 3 | 5 | door |",
        "Step 1: 3 s",
        "The sound starts at 3 s, and ends at 5 s",
    ],
)
def test_no_time_is_made_up(line):
    assert lists.timed_lines(line) == []


@pytest.mark.parametrize(
    "text",
    [
        "Sound: a door\nStart time: 3.5 s\nEnd time: 4.5 s",
        "**Door knock**\n- Start: 3.5 s\n- Duration: 1.2 s",
        "1. Door knock\n   Time: 3.5 s",
        "1 - a door\n2 - a bell",
        "(1) a door\n(2) a bell\n(3) a dog",
        "1 - 3 - a door\n2 - 5 - a bell",
    ],
)
def test_no_time_is_made_up_over_several_lines(text):
    found, unread = lists.read_list(text)
    assert found == [] and len(unread) == len(text.splitlines())


@pytest.mark.parametrize(
    "text",
    [
        "(1) a door at 5.0 seconds\n(2) a bell at 9.0 seconds",
        "[1] a door at 5 s\n[2] a bell at 9 s",
        "1 - a door (5.0 s)\n2 - a bell (9.0 s)",
        "1. a door (5.0 s)\n2. a bell (9.0 s)",
        "5 - a door\n9 - a bell",
        "[5] a door\n[9] a bell",
    ],
)
def test_numbers_that_count_the_lines_are_no_times(text):
    assert lists.timed_lines(text) == [(5, "a door"), (9, "a bell")]


def test_a_number_that_does_not_count_is_the_time_although_another_follows():
    text = "3 - a door\n7 - a dog barks (2 s)"
    assert lists.timed_lines(text) == [(3, "a door"), (7, "a dog barks (2 s)")]
    text = "1 - a dog barks (2 s)\n3.5 - a door"
    assert lists.timed_lines(text) == [(1, "a dog barks (2 s)"), (3.5, "a door")]


def test_half_of_a_numbered_list_has_times():
    for form in ("{} - ", "({}) ", "{}: "):
        text = f"{form.format(1)}a door at 5 s\n{form.format(2)}a bell"
        assert lists.read_list(text) == ([(5, "a door")], [f"{form.format(2)}a bell"])


def test_what_was_not_understood():
    text = "Here are the 2 sounds in the clip:\n\n| Time | Sound |\n|---|---|\n| 3.5 | a door |"
    assert lists.read_list(text) == ([(3.5, "a door")], [])
    assert lists.read_list("Nothing.") == lists.read_list(None) == ([], [])
    text = "0.0 - speech\n- a dog barking (throughout).\nTotal length: 30 seconds"
    unread = ["a dog barking (throughout).", "Total length: 30 seconds"]
    assert lists.read_list(text) == ([(0, "speech")], unread)


def test_a_number_before_a_colon_is_a_time_unless_it_counts_the_lines():
    assert lists.timed_lines("3: a door\n7: a bell") == [(3, "a door"), (7, "a bell")]
    assert lists.timed_lines("1: a door\n2: a bell") == [(1, "a door"), (2, "a bell")]
    assert lists.timed_lines("1: a door at 5 s\n2: a bell at 9 s") == [(5, "a door"), (9, "a bell")]
    assert lists.timed_lines("1: 5 s - a door\n2: 9 s - a bell") == [(5, "a door"), (9, "a bell")]


def test_the_asked_form_keeps_what_the_sound_lasts():
    text = "5.0 - silence (3 s)\n5 - 2 dogs bark\n8.0 - 3-second beep\n1 - a hum - 2 s"
    assert lists.timed_lines(text) == [
        (5, "silence (3 s)"),
        (5, "2 dogs bark"),
        (8, "3-second beep"),
        (1, "a hum - 2 s"),
    ]


def test_a_whole_answer_with_other_text_around_it():
    text = "Here are the sounds:\n\n1. **0:03** - a door\n2. **0:07** - a bell\n\nThat is all."
    assert lists.timed_lines(text) == [(3, "a door"), (7, "a bell")]


@pytest.mark.parametrize(
    "text", ["nothing", "Nothing.", "**Nothing**", "None", "No sounds.", "Nothing, only a voice."]
)
def test_answers_that_say_nothing(text):
    assert lists.says_nothing(text)


@pytest.mark.parametrize(
    "text",
    ["", "Nothing but a dog barking", "I cannot hear.", "No music, but a dog barks", "None of it"],
)
def test_answers_that_do_not(text):
    assert not lists.says_nothing(text)


def test_several_sounds_in_one_sentence():
    text = "Laughter at 5.6 seconds, knocking at 16.2 seconds, and music at 0:19."
    wanted = [(5.6, "Laughter"), (16.2, "knocking"), (19.0, "music")]
    assert lists.timed_lines(text) == wanted


def test_a_sentence_that_does_not_fit_is_left_out_not_guessed():
    text = "Laughter at 5.6 seconds, then maybe a dog, and later music; it ends at 19 seconds"
    assert lists.timed_lines(text) == []
