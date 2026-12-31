"""The command line."""

from __future__ import annotations

import argparse
import json
import os
import sys

from how_it_sounds import HowItSoundsError, __version__, check, config, pipeline, programs
from how_it_sounds.engines import server
from how_it_sounds.report import limits, report
from how_it_sounds.source import secs

USAGE = """\
how-it-sounds LINK|FILE [--start 1:20] [--end 2:40]   the report
how-it-sounds compare TAKE_A TAKE_B                   the same words twice: how do they differ
how-it-sounds ask LINK|FILE "question" "answer" "answer" ...
                                                      pick one answer (needs a model)
how-it-sounds use URL [--name NAME] [--serve COMMAND] use the audio model on your server
how-it-sounds use none                                go back to numbers only
how-it-sounds check                                   does the model hear at all?
how-it-sounds limits                                  what was tested, and what it can't judge
how-it-sounds clear                                   delete kept downloads, reports and copies
how-it-sounds mcp                                     the server an assistant starts
"""


def parser(command: str, description: str) -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog=f"how-it-sounds {command}".strip(),
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )


def times(arguments: argparse.ArgumentParser) -> None:
    arguments.add_argument("--start", help="begin here, like 1:20 or 80")
    arguments.add_argument("--end", help="stop here")


def run_report(argv: list[str]) -> None:
    arguments = parser("", "Tells how a video or recording sounds, with times.\n\n" + USAGE)
    arguments.add_argument("source", help="a link or a file")
    times(arguments)
    arguments.add_argument("--redo", action="store_true", help="listen again, ignore the cache")
    arguments.add_argument("--json", action="store_true", help="everything that was found")
    arguments.add_argument("--numbers-only", action="store_true", help="measurements, no model")
    arguments.add_argument("--model", help="model name to send to your server, for this run")
    arguments.add_argument("--version", action="version", version=__version__)
    options = arguments.parse_args(argv)
    record = pipeline.work(
        options.source,
        secs(options.start),
        secs(options.end),
        redo=options.redo,
        numbers_only=options.numbers_only,
        model_name=options.model,
    )
    print(json.dumps(record) if options.json else report(record))


def run_compare(argv: list[str]) -> None:
    arguments = parser("compare", "Two takes of the same words.")
    arguments.add_argument("take_a")
    arguments.add_argument("take_b")
    arguments.add_argument("--numbers-only", action="store_true", help="measurements, no model")
    options = arguments.parse_args(argv)
    print(pipeline.compare(options.take_a, options.take_b, options.numbers_only))


def run_ask(argv: list[str]) -> None:
    arguments = parser("ask", "One question with fixed answers, about up to 30 seconds.")
    arguments.add_argument("source")
    arguments.add_argument("question")
    arguments.add_argument("answers", nargs="+")
    times(arguments)
    options = arguments.parse_args(argv)
    print(
        pipeline.ask(
            options.source,
            options.question,
            options.answers,
            secs(options.start),
            secs(options.end),
        )
    )


def run_use(argv: list[str]) -> None:
    arguments = parser("use", "Use the audio model served at URL, or `none` for numbers only.")
    arguments.add_argument("url", help="for example http://127.0.0.1:8080, or none")
    arguments.add_argument("--name", help="model name, if the server holds several")
    arguments.add_argument(
        "--allow-remote",
        action="store_true",
        help="allow a server on another computer: the sound is sent to it",
    )
    arguments.add_argument(
        "--serve",
        metavar="COMMAND",
        help="the command that starts the server: it then runs only while it is needed",
    )
    options = arguments.parse_args(argv)
    if options.url == "none":
        config.save(url=None, name=None, allow_remote=None, check=None, key=None, serve=None)
        print("No model. Reports give the measured numbers only.")
        return
    url = server.base_url(options.url).removesuffix("/v1")
    remote = not server.is_loopback(url)
    if remote and options.serve:
        raise HowItSoundsError("--serve is for a server on this computer.")
    if remote and options.allow_remote:
        server.allow_remote(url)
    server.require_allowed(url)
    with pipeline.one_run():  # from reading the settings to saving them: no other run in between
        saved = config.saved()
        same = server.same_server(saved.get("url"), url)
        # A saved key was given for the saved address. It never goes to another one.
        key = os.environ.get("HOW_IT_SOUNDS_KEY") or (saved.get("key") if same else None)
        model = pipeline.Model("server", url, options.name, key, options.serve)
        with model.ear() as ear:
            name = ear.name
            result = check.run(ear)  # a server that cannot take sound raises; nothing is saved
        settings = {
            "url": url,
            "name": name or "",  # "" = it gives no name, so there is no need to ask again
            "check": result,
            "allow_remote": remote or None,
            "serve": options.serve,
        }
        config.save(**settings, **({} if same else {"key": None}))
    print(check.describe(result))
    print(f"Saved: {url}" + (f" ({pipeline.short_name(name)})" if name else ""))
    if options.serve:
        print("The server is started when a model is needed and stopped afterwards.")
    if remote:
        print("This server is on another computer: every clip is sent to it.")
    if os.environ.get("HOW_IT_SOUNDS_URL"):
        print("Note: HOW_IT_SOUNDS_URL is set and still wins over what was saved.")


def run_check(argv: list[str]) -> None:
    parser("check", "Does the configured model hear at all?").parse_args(argv)
    model = pipeline.choose_model()
    if model.kind == "numbers":
        raise HowItSoundsError("No model to check. Run: how-it-sounds use URL")
    with pipeline.one_run():
        with model.ear() as ear:
            result = check.run(ear)
        if server.same_server(config.saved().get("url"), model.url):
            config.save(check=result)
    print(check.describe(result))
    if not result["passed"]:
        sys.exit(1)


def run_limits(argv: list[str]) -> None:
    parser("limits", "What was tested, and what it can't judge.").parse_args(argv)
    print(limits())


def run_clear(argv: list[str]) -> None:
    parser(
        "clear",
        "Delete what is kept: downloaded sound, finished reports, half-done work and the packed "
        "copy of the timeline model. Settings stay.",
    ).parse_args(argv)
    with pipeline.one_run():
        freed = config.clear_cache()
    print(f"Deleted {size(freed)} from {config.cache_dir()}. Your settings are kept.")


def size(count: float) -> str:
    if count < 1000:
        return f"{count:.0f} bytes"
    for unit in ("kB", "MB", "GB"):
        count /= 1000
        if count < 1000 or unit == "GB":
            break
    return f"{count:.1f} {unit}"


def run_mcp(argv: list[str]) -> None:
    parser("mcp", "The MCP server, on stdin and stdout.").parse_args(argv)
    from how_it_sounds.mcp_server import serve

    serve()


COMMANDS = {
    "compare": run_compare,
    "ask": run_ask,
    "use": run_use,
    "check": run_check,
    "limits": run_limits,
    "clear": run_clear,
    "mcp": run_mcp,
}


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    for stream in (sys.stdout, sys.stderr):  # a Windows console may not be UTF-8
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if not argv:
        argv = ["--help"]
    with programs.leaving_on_signals():
        try:
            if argv[0] in COMMANDS:
                COMMANDS[argv[0]](argv[1:])
            else:
                run_report(argv)
        except HowItSoundsError as error:
            sys.exit(f"how-it-sounds: {error}")
