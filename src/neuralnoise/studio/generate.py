import json
import logging
from pathlib import Path

from pydub import AudioSegment

from neuralnoise.models import AudioFormat, ShowNotes, StudioConfig
from neuralnoise.studio.studio import PodcastStudio, join_sections, load_config
from neuralnoise.studio.tags import tag_mp3

logger = logging.getLogger(__name__)


def generate_podcast_episode(
    name: str,
    content: str,
    config: StudioConfig | str | Path,
    format: AudioFormat = "wav",
    only_script: bool = False,
) -> AudioSegment | None:
    """Generate a podcast episode from a given content.

    Args:
        name: Name of the podcast episode.
        content: Content to generate the podcast episode from.
        config: Studio configuration, or the path to a JSON configuration file.
        format: Format of the podcast episode. An MP3 also gets the show notes
            (title, description and chapters) as ID3 tags.
        only_script: Whether to only generate the script and not the podcast.
    """
    # Create output directory
    output_dir = Path("output") / name
    output_dir.mkdir(parents=True, exist_ok=True)

    studio = PodcastStudio(work_dir=output_dir, config=load_config(config))

    # Generate the script
    script_path = output_dir / "script.json"

    if script_path.exists():
        logger.info("💬  Loading cached script")
        script = json.loads(script_path.read_text())
    else:
        logger.info("💬  Generating podcast script")
        script = studio.generate_script(content)

        script_path.write_text(json.dumps(script, ensure_ascii=False))
        if script.get("show_notes"):
            notes = ShowNotes.model_validate(script["show_notes"])
            (output_dir / "show_notes.md").write_text(notes.to_markdown())

    if only_script:
        return None

    # Generate audio segments and create the podcast
    logger.info("🎙️  Recording podcast episode")
    sections = studio.record_sections(script)
    podcast = join_sections(sections)

    # Export podcast
    podcast_filepath = output_dir / f"output.{format}"
    logger.info("️💾  Exporting podcast to %s", podcast_filepath)
    podcast.export(podcast_filepath, format=format)
    if format == "mp3" and script.get("show_notes"):
        notes = ShowNotes.model_validate(script["show_notes"])
        tag_mp3(podcast_filepath, notes, [len(section) for section in sections])

    logger.info("✅  Podcast generation complete")

    return podcast
