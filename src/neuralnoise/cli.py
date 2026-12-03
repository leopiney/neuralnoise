import logging
import shutil
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError
from tabulate import tabulate

from neuralnoise.extract import extract_content
from neuralnoise.studio import curate_content, generate_podcast_episode
from neuralnoise.utils import package_root

app = typer.Typer()

load_dotenv()
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def _gather_content(inputs: list[str] | None, topic: str | None, config: Path) -> str:
    """Extract the content of ``inputs`` and of the sources the Content curator
    finds about ``topic``."""
    parts = []
    if inputs:
        typer.secho(f"Extracting content from inputs {inputs}", fg=typer.colors.YELLOW)
        parts.append(extract_content(inputs))
    if topic:
        typer.secho(f"Curating content about {topic!r}", fg=typer.colors.YELLOW)
        parts.append(curate_content(topic, config))
    return "\n\n".join(parts)


@app.command()
def generate(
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
    ] = Path("config/config_elevenlabs.json"),
    only_script: Annotated[
        bool, typer.Option(help="Only generate the script and exit")
    ] = False,
) -> None:
    """
    Generate a script from one or more input text files using the specified configuration.

    For example:

    nn generate <url|file> [<url|file>...] --name <name> --config config/config_elevenlabs.json

    nn generate --topic "<topic>" --name <name>
    """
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
    generate_podcast_episode(
        name,
        content,
        config=config,
        only_script=only_script,
    )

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
        audio_files = list(episode.glob("*.wav")) + list(episode.glob("*.mp3"))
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


@app.command()
def init(
    output_path: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Directory where prompts will be copied to",
            show_default=True,
        ),
    ] = Path("prompts"),
) -> None:
    """
    Initialize a local copy of the default prompts.
    Creates a directory with the default prompt templates.

    Example:
        nn init
        nn init --output custom/path/prompts
    """
    source_dir = package_root / "prompts"

    if output_path.exists():
        typer.echo(f"Directory {output_path} already exists. Skipping initialization.")
        return

    try:
        shutil.copytree(source_dir, output_path)
        typer.echo(f"Successfully created prompts directory at {output_path}")
        typer.echo("You can now customize these prompts for your podcast generation.")
    except OSError as e:
        typer.echo(f"Error creating prompts directory: {e}")
        raise typer.Exit(1) from e


if __name__ == "__main__":
    app()
