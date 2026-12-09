import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

from pydub import AudioSegment
from pydub.effects import normalize
from tqdm.auto import tqdm

from neuralnoise.llm import AnyLLMConfig
from neuralnoise.media import strip_embedded_media, strip_media
from neuralnoise.models import LLMSettings, StudioConfig
from neuralnoise.prompt_manager import PromptManager, PromptType
from neuralnoise.studio.agents.agents_manager import AgentsManager
from neuralnoise.studio.agents.content_curator_agent import ContentCurator
from neuralnoise.studio.agents.media_describer_agent import MediaDescriber
from neuralnoise.studio.agents.state import (
    AGENT_NAMES,
    CONTENT_CURATOR,
    MEDIA_DESCRIBER,
)
from neuralnoise.studio.audio import load_show_audio
from neuralnoise.tts import check_providers, generate_audio_segment


def join_sections(sections: list[AudioSegment]) -> AudioSegment:
    """Join the recordings of the sections into one normalized episode."""
    return normalize(sum(sections, AudioSegment.empty()))


def load_config(config: StudioConfig | str | Path) -> StudioConfig:
    """Return ``config``, reading it first if it is the path to a JSON file."""
    if isinstance(config, StudioConfig):
        return config
    return StudioConfig.model_validate_json(Path(config).read_text())


def model_configs(settings: LLMSettings) -> dict[str, AnyLLMConfig]:
    """The model of each agent, by agent name: its own model if ``settings`` names
    one, otherwise the default model."""
    if unknown := set(settings.agent_models) - set(AGENT_NAMES):
        raise ValueError(
            f"Unknown agents in llm.agent_models: {sorted(unknown)}. "
            f"The agents are {list(AGENT_NAMES)}."
        )
    return {
        name: AnyLLMConfig(model=settings.agent_models.get(name, settings.model))
        for name in AGENT_NAMES
    }


def create_prompt_manager(config: StudioConfig) -> PromptManager:
    """Load the prompts with the show, format, speakers and sponsors of ``config``.
    ``host`` is the first speaker and ``guest`` the second, or the host again in a
    show with a single speaker."""
    show, dump = config.show, config.model_dump(mode="json")
    host, guest = [*config.speakers, *config.speakers][:2]
    return PromptManager(
        config.prompts_dir,
        language=show.language,
        format=show.format,
        host=host,
        guest=guest,
        min_segments=show.min_segments,
        max_segments=show.max_segments,
        show=json.dumps(dump["show"], indent=2),
        speakers=json.dumps(dump["speakers"], indent=2),
        sponsors=json.dumps(dump["sponsors"], indent=2),
    )


def curate_content(topic: str, config: StudioConfig | str | Path) -> str:
    """Research ``topic`` on the web with the ContentCuratorAgent and return the
    content of the sources it picked, ready for :meth:`PodcastStudio.generate_script`."""
    studio_config = load_config(config)
    prompt = create_prompt_manager(studio_config).get_prompt(PromptType.CONTENT_CURATOR)
    curator = ContentCurator(prompt, model_configs(studio_config.llm)[CONTENT_CURATOR])
    return asyncio.run(curator.curate(topic))


def describe_media(content: str, config: StudioConfig | str | Path) -> str:
    """Replace the images and videos that ``content`` references with what the
    MediaDescriberAgent sees in them, so the agents that write the script can use it.
    A configuration with ``describe_media`` off removes them instead."""
    studio_config = load_config(config)
    if not studio_config.describe_media:
        return strip_media(content)
    prompt = create_prompt_manager(studio_config).get_prompt(PromptType.MEDIA_DESCRIBER)
    describer = MediaDescriber(
        prompt, model_configs(studio_config.llm)[MEDIA_DESCRIBER]
    )
    return asyncio.run(describer.describe(content))


class PodcastStudio:
    """Manages the end-to-end process of podcast generation using agents and TTS."""

    def __init__(self, work_dir: str | Path, config: StudioConfig) -> None:
        """
        Args:
            work_dir: Working directory for outputs and intermediate files
            config: Studio configuration with show details, speakers etc.
        """
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        # A missing music file fails here, before any LLM or TTS call.
        if config.audio:
            config.audio.check_files()
        self.prompt_manager = create_prompt_manager(config)
        self.agents_manager = AgentsManager(
            config=model_configs(config.llm),
            prompt_manager=self.prompt_manager,
            sponsor_break=bool(config.sponsors),
        )

    def generate_script(self, content: str) -> dict[str, Any]:
        """Generate a podcast script with the agents and return the sections, the
        show notes and the conversation transcript."""
        # Content that did not go through describe_media still embeds PDF figures.
        content = strip_embedded_media(content)
        initial_message = self.prompt_manager.get_prompt(PromptType.USER_MESSAGE)
        result = self.agents_manager.run(content, initial_message)

        (self.work_dir / "final_state.json").write_text(
            result.state.model_dump_json(indent=4)
        )
        if not result.state.section_scripts:
            raise RuntimeError(
                f"The agents did not write any section ({result.close_reason})"
            )

        state = result.state.model_dump(mode="json")
        return {
            "sections": state["section_scripts"],
            "show_notes": state["show_notes"],
            "messages": result.transcript,
        }

    def generate_podcast_from_script(self, script: dict[str, Any]) -> AudioSegment:
        """Generate the podcast audio from the script using TTS."""
        episode, _ = self.mix(self.record_sections(script))
        return episode

    def mix(self, sections: list[AudioSegment]) -> tuple[AudioSegment, list[int]]:
        """The episode from the recordings of its sections, with the music of the
        ``audio`` configuration, and the length of the chapter of each section.

        The voices are normalized before the music goes in, so they sound the same
        with or without it.
        """
        show_audio = load_show_audio(self.config.audio, self.work_dir / "music")
        lengths = [len(section) for section in sections]
        episode = show_audio.mix(join_sections(sections), lengths)
        return episode, show_audio.chapter_lengths(lengths)

    def record_sections(self, script: dict[str, Any]) -> list[AudioSegment]:
        """Voice the script with TTS: one recording per section, in order, so the
        chapters of the episode can start where their section does.

        Raises ``ValueError``, before any TTS call, when a segment's speaker is not
        in the configuration, and ``TTSSetupError`` when a speaker's TTS engine is not
        installed."""
        sections = script["sections"]
        section_ids = sorted(sections, key=int)
        segments = [
            (section_id, segment)
            for section_id in section_ids
            for segment in sections[section_id].get("segments", [])
        ]
        speakers_used = {s["speaker"] for _, s in segments}
        if unknown := speakers_used - set(self.config.speakers):
            raise ValueError(
                f"The script has lines for speakers {sorted(unknown)}, which are not "
                f"in the configuration's speakers {list(self.config.speakers)}. Add "
                "them, or fix or delete the episode's script.json."
            )

        # Before the first line: a missing TTS extra would fail halfway otherwise.
        check_providers(self.config.speakers[speaker] for speaker in speakers_used)

        temp_dir = self.work_dir / "segments"
        temp_dir.mkdir(exist_ok=True)

        recordings = {section_id: AudioSegment.empty() for section_id in section_ids}
        for section_id, segment in tqdm(segments, desc="Generating audio segments"):
            speaker = self.config.speakers[segment["speaker"]]
            text = segment["content"].replace("¡", "").replace("¿", "")
            content_hash = hashlib.md5(text.encode("utf-8")).hexdigest()
            # The TTS layer adds the provider, the voice and the audio format.
            segment_path = temp_dir / f"{section_id}_{segment['id']}_{content_hash}"
            audio = generate_audio_segment(text, speaker, output_path=segment_path)
            if blank_duration := segment.get("blank_duration"):
                audio += AudioSegment.silent(duration=blank_duration * 1000)
            recordings[section_id] += audio

        return list(recordings.values())
