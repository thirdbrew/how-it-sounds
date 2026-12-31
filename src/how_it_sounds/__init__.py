"""how-it-sounds: give it a link or a file and it says how it sounds, with times."""

__version__ = "0.1.0"

SAMPLE_RATE = 16000


class HowItSoundsError(RuntimeError):
    """A problem the user can read about and fix. The command line prints it without a traceback."""
