import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from dotenv import find_dotenv, load_dotenv
from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError
from tabulate import tabulate

from neuralnoise.extract import extract_content
from neuralnoise.models import AUDIO_FORMATS, AudioFormat, AudioSettings, StudioConfig
from neuralnoise.studio import (
    curate_content,
    describe_media,
    generate_podcast_episode,
)
from neuralnoise.tts import PROVIDERS, TTSSetupError, check_providers, list_voices
from neuralnoise.utils import package_root
from neuralnoise.wizard import (
    ELEVENLABS_API_KEY,
    QUESTIONS,
    build_config,
    default_config,
    get_value,
    missing_api_keys,
    parse_assignments,
    questions,
    save_api_key,
)

DEFAULT_CONFIG = Path("neuralnoise.json")
ENV_FILE = Path(".env")
PROMPTS_DIR = Path("prompts")

app = typer.Typer()

# The .env of the folder the command runs in (or of a folder above it).
load_dotenv(find_dotenv(usecwd=True))
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def _gather_content(inputs: list[str] | None, topic: str | None, config: Path) -> str:
    """Extract the content of ``inputs`` and of the sources the Content curator
    finds about ``topic``, with their images and videos described by the Media
    describer."""
    parts = []
    if inputs:
        typer.secho(f"Extracting content from inputs {inputs}", fg=typer.colors.YELLOW)
        parts.append(extract_content(inputs))
    if topic:
        typer.secho(f"Curating content about {topic!r}", fg=typer.colors.YELLOW)
        parts.append(curate_content(topic, config))
    return describe_media("\n\n".join(parts), config)


def _studio_config(config: Path, audio: dict[str, Any]) -> StudioConfig:
    """The configuration at ``config``, with the ``audio`` options given on the
    command line in place of the ones of its audio section."""
    studio_config = StudioConfig.model_validate_json(config.read_text())
    if options := {key: value for key, value in audio.items() if value is not None}:
        current = studio_config.audio or AudioSettings()
        studio_config.audio = AudioSettings.model_validate(
            {**current.model_dump(), **options}
        )
    # Before the content is extracted, like the music files below: a missing TTS
    # extra would otherwise fail only after the web scraping and the LLM calls.
    try:
        check_providers(studio_config.speakers.values())
    except TTSSetupError as error:
        typer.secho(str(error), fg=typer.colors.RED)
        raise typer.Exit(1) from error
    if studio_config.audio:
        # Before the content is extracted: a missing music file would otherwise
        # fail only after the web scraping and the LLM calls.
        try:
            studio_config.audio.check_files()
        except FileNotFoundError as error:
            typer.secho(str(error), fg=typer.colors.RED)
            raise typer.Exit(1) from error
    return studio_config


AUDIO_OPTION = "Overrides the audio section of the configuration."


# Typer takes each command-line option as a parameter, so the options cannot be split out.
@app.command()
def generate(  # noqa: PLR0913
    name: Annotated[str, typer.Option(help="Name of the podcast episode")],
    input: Annotated[
        list[str] | None,
        typer.Argument(
            help="Paths to input files or URLs. Can specify multiple inputs.",
        ),
    ] = None,
    topic: Annotated[
        str | None,
        typer.Option(
            help="Topic for the Content curator to research on the web. Can be used "
            "instead of, or along with, the inputs."
        ),
    ] = None,
    config: Annotated[
        Path, typer.Option(help="Path to the podcast configuration file")
    ] = DEFAULT_CONFIG,
    only_script: Annotated[
        bool, typer.Option(help="Only generate the script and exit")
    ] = False,
    format: Annotated[
        AudioFormat,
        typer.Option(
            help="Audio format of the episode. An MP3 gets the show notes (title, "
            "description and chapters) as ID3 tags, ready for podcast hosting."
        ),
    ] = "wav",
    intro: Annotated[
        Path | None,
        typer.Option(help=f"Music file played before the first line. {AUDIO_OPTION}"),
    ] = None,
    outro: Annotated[
        Path | None,
        typer.Option(help=f"Music file played after the last line. {AUDIO_OPTION}"),
    ] = None,
    intro_prompt: Annotated[
        str | None,
        typer.Option(
            help="Description of the intro music for ElevenLabs to compose when no "
            f"intro file is set. {AUDIO_OPTION}"
        ),
    ] = None,
    outro_prompt: Annotated[
        str | None,
        typer.Option(
            help="Description of the outro music for ElevenLabs to compose when no "
            f"outro file is set. {AUDIO_OPTION}"
        ),
    ] = None,
    section_transition: Annotated[
        Path | None,
        typer.Option(help=f"Sound file played between two sections. {AUDIO_OPTION}"),
    ] = None,
) -> None:
    """
    Generate a script from one or more input text files using the specified configuration.

    For example:

    nn generate <url|file> [<url|file>...] --name <name>

    nn generate --topic "<topic>" --name <name> --config my-show.json

    nn generate <url|file> --name <name> --format mp3

    nn generate <url|file> --name <name> --intro-prompt "Upbeat synth jingle"
    """
    if not config.exists():
        typer.secho(
            f"No configuration at {config}. Create one with `nn init`.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(1)

    studio_config = _studio_config(
        config,
        {
            "intro": intro,
            "outro": outro,
            "intro_prompt": intro_prompt,
            "outro_prompt": outro_prompt,
            "section_transition": section_transition,
        },
    )

    typer.secho(f"Generating podcast episode {name}", fg=typer.colors.GREEN)

    output_dir = Path("output") / name
    output_dir.mkdir(parents=True, exist_ok=True)

    content_path = output_dir / "content.md"

    if content_path.exists():
        with open(content_path) as f:
            content = f.read()
    else:
        if not input and not topic:
            typer.secho(
                "No input provided. Please specify input files, URLs or a --topic.",
                fg=typer.colors.RED,
            )
            raise typer.Exit(1)

        try:
            content = _gather_content(input, topic, config)
        except ValueError as error:
            typer.secho(str(error), fg=typer.colors.RED)
            raise typer.Exit(1) from error

        with open(content_path, "w") as f:
            f.write(content)

    typer.secho(f"Generating podcast episode {name}", fg=typer.colors.GREEN)
    try:
        generate_podcast_episode(
            name,
            content,
            config=studio_config,
            format=format,
            only_script=only_script,
        )
    except TTSSetupError as error:
        # A model that did not download, or a missing espeak-ng: say how to fix it.
        typer.secho(str(error), fg=typer.colors.RED)
        raise typer.Exit(1) from error

    typer.secho(
        f"Podcast generation complete. Output saved to {output_dir}",
        fg=typer.colors.GREEN,
    )


def get_audio_length(file_path: Path) -> float:
    """Get the length of an audio file in seconds."""
    try:
        audio = AudioSegment.from_file(file_path)
        return len(audio) / 1000  # Convert milliseconds to seconds
    except CouldntDecodeError:
        typer.echo(f"Error: Couldn't decode audio file {file_path}")
        return -1.0


@app.command("list")
def list_episodes() -> None:
    """
    List all generated podcast episodes stored in the 'output' folder,
    including their audio file length in minutes. Episodes with invalid audio files are filtered out.
    """
    output_dir = Path("output")
    if not output_dir.exists():
        typer.echo("No episodes found. The 'output' folder does not exist.")
        return

    episodes = [d for d in output_dir.iterdir() if d.is_dir()]

    if not episodes:
        typer.echo("No episodes found in the 'output' folder.")
        return

    episode_data = []
    for episode in sorted(episodes):
        audio_files = [
            path
            for extension in AUDIO_FORMATS
            for path in episode.glob(f"*.{extension}")
        ]
        if audio_files:
            audio_file = audio_files[0]  # Take the first audio file found
            length_seconds = get_audio_length(audio_file)
            if length_seconds != -1:  # Filter out invalid audio files
                length_minutes = length_seconds / 60  # Convert seconds to minutes
                episode_data.append(
                    [episode.name, audio_file.name, f"{length_minutes:.2f}"]
                )
        else:
            episode_data.append([episode.name, "No audio file", "N/A"])

    if not episode_data:
        typer.echo("No valid episodes found.")
        return

    headers = ["Episode", "Audio File", "Length (minutes)"]
    table = tabulate(episode_data, headers=headers, tablefmt="grid")
    typer.echo("Generated podcast episodes:")
    typer.echo(table)


def _in_terminal() -> bool:
    return sys.stdin.isatty()


def _ask(answers: dict[str, str]) -> dict[str, str]:
    """Ask the questions ``answers`` does not answer yet, one at a time: a host's
    provider decides which voice question comes next."""
    defaults = default_config()
    answers = dict(answers)
    while open_questions := questions(answers):
        question = open_questions[0]
        default = question.default or str(get_value(defaults, question.key))
        answers[question.key] = typer.prompt(question.text, default=default)
    return answers


def _ask_api_keys(config: StudioConfig, interactive: bool) -> None:
    """Ask for the missing API keys and save them to .env; report the ones still
    missing."""
    if interactive:
        for names in missing_api_keys(config):
            value = typer.prompt(
                f"{names[0]} (Enter to skip)",
                default="",
                hide_input=True,
                show_default=False,
            )
            if value:
                save_api_key(ENV_FILE, names[0], value)
    for names in missing_api_keys(config):
        typer.secho(
            f"Missing {' or '.join(names)}: add it to {ENV_FILE} or the environment.",
            fg=typer.colors.YELLOW,
        )


def _copy_prompts(path: Path) -> None:
    if path.exists():
        typer.echo(f"Directory {path} already exists; keeping its prompts.")
        return
    try:
        shutil.copytree(package_root / "prompts", path)
    except OSError as error:
        typer.secho(f"Error copying the prompts: {error}", fg=typer.colors.RED)
        raise typer.Exit(1) from error
    typer.echo(f"Copied the default prompts to {path}; edit them to change the show.")


@app.command()
def init(
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Where to write the configuration")
    ] = DEFAULT_CONFIG,
    assignments: Annotated[
        list[str] | None,
        typer.Option(
            "--set",
            help="Answer a question up front, as key=value. Keys: "
            + ", ".join(dict.fromkeys(question.key for question in QUESTIONS))
            + ", or any other key of the configuration.",
        ),
    ] = None,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes", "-y", help="Ask nothing: take the defaults and the --set values"
        ),
    ] = False,
    force: Annotated[
        bool, typer.Option(help="Overwrite the configuration if it exists")
    ] = False,
    prompts: Annotated[
        bool,
        typer.Option(help=f"Also copy the default prompts to {PROMPTS_DIR}/"),
    ] = False,
) -> None:
    """
    Create the podcast configuration, asking about the show, the hosts and the API keys.

    Without a terminal (an agent, a script) it asks nothing, like --yes.

    Example:
        nn init
        nn init --yes --set show.name="Rust Weekly" --set llm.model=anthropic:claude-sonnet-5-5
    """
    if output.exists() and not force:
        typer.secho(
            f"{output} already exists; pass --force to overwrite it.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(1)

    interactive = not yes and _in_terminal()
    try:
        answers = parse_assignments(assignments or [])
        if prompts:
            answers["prompts_dir"] = str(PROMPTS_DIR)
        config = build_config(_ask(answers) if interactive else answers)
    except ValueError as error:
        typer.secho(f"Invalid configuration: {error}", fg=typer.colors.RED)
        raise typer.Exit(1) from error

    if prompts:
        _copy_prompts(PROMPTS_DIR)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(config.model_dump_json(indent=2, exclude_none=True) + "\n")
    typer.secho(f"Wrote {output}", fg=typer.colors.GREEN)

    _ask_api_keys(config, interactive)
    config_option = "" if output == DEFAULT_CONFIG else f" --config {output}"
    typer.echo(f"Next: nn generate --name <episode>{config_option} <url|file>")


@app.command()
def voices(
    search: Annotated[
        str | None, typer.Option(help="Only the voices whose name matches")
    ] = None,
    provider: Annotated[
        str,
        typer.Option(help=f"TTS provider: {', '.join(PROVIDERS)}"),
    ] = "elevenlabs",
    model: Annotated[
        str | None,
        typer.Option(help="Hugging Face model ID of a local provider, if not its own"),
    ] = None,
) -> None:
    """
    List the voices of a TTS provider, to pick the hosts' voices: the ElevenLabs
    voices of your account, or the voices of a local model (downloaded on first use).
    """
    if provider not in PROVIDERS:
        typer.secho(
            f"Unknown provider {provider!r}: choose one of {', '.join(PROVIDERS)}.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(1)
    if provider == "elevenlabs" and not os.getenv(ELEVENLABS_API_KEY):
        typer.secho(
            f"Set {ELEVENLABS_API_KEY} in {ENV_FILE} or the environment.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(1)
    try:
        rows = list_voices(search, provider, model)
    except TTSSetupError as error:
        typer.secho(str(error), fg=typer.colors.RED)
        raise typer.Exit(1) from error
    if not rows:
        typer.echo("No voices found.")
        return
    headers = ["Voice ID", "Name", "Category", "Labels"]
    typer.echo(tabulate(rows, headers=headers, tablefmt="simple"))


if __name__ == "__main__":
    app()
