import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from ag2.config import ModelConfig, OpenAIConfig
from pydub import AudioSegment
from pydub.effects import normalize
from tqdm.auto import tqdm

from neuralnoise.models import StudioConfig
from neuralnoise.prompt_manager import PromptManager, PromptType
from neuralnoise.studio.agents.agents_manager import AgentsManager
from neuralnoise.tts import generate_audio_segment
from neuralnoise.utils import package_root

logger = logging.getLogger(__name__)


class PodcastStudio:
    """Manages the end-to-end process of podcast generation using agents and TTS."""

    def __init__(
        self, work_dir: str | Path, config: StudioConfig, max_round: int = 200
    ) -> None:
        """
        Initialize the podcast studio with configuration.

        Args:
            work_dir: Working directory for outputs and intermediate files
            config: Studio configuration with show details, speakers etc.
            max_round: Maximum number of agent turns while writing the script
        """
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.language = config.show.language
        self.max_round = max_round

        # Initialize the prompt manager
        prompts_dir = (
            config.prompts_dir if config.prompts_dir else package_root / "prompts"
        )
        self.prompt_manager = PromptManager(
            prompts_dir=prompts_dir,
            language=self.language,
        )

        config_dict = self.config.model_dump()
        self.prompt_manager.update_prompts(
            min_segments=str(self.config.show.min_segments),
            max_segments=str(self.config.show.max_segments),
            show=json.dumps(config_dict["show"], indent=2),
            speakers=json.dumps(config_dict["speakers"], indent=2),
        )

        # Create agents manager with the required parameters
        self.agents_manager = AgentsManager(
            config=self._model_config(),
            prompt_manager=self.prompt_manager,
            max_turns=max_round,
        )

    def _model_config(self) -> ModelConfig:
        """Model used by every agent. The API key is read from OPENAI_API_KEY."""
        return OpenAIConfig(model="gpt-4o")

    def generate_script(self, content: str) -> dict[str, Any]:
        """Generate a podcast script with the agents and return the sections and the
        conversation transcript."""
        logger.debug("Content length: %d", len(content))
        initial_message = self.prompt_manager.get_prompt(PromptType.USER_MESSAGE)
        result = self.agents_manager.run(content, initial_message)

        (self.work_dir / "final_state.json").write_text(
            result.state.model_dump_json(indent=4)
        )
        if not result.state.section_scripts:
            raise RuntimeError(
                f"The agents did not write any section ({result.close_reason})"
            )

        return {
            "sections": {
                str(index): section
                for index, section in sorted(result.state.section_scripts.items())
            },
            "messages": result.transcript,
        }

    def generate_podcast_from_script(self, script: dict[str, Any]) -> AudioSegment:
        """Generate the podcast audio from the script using TTS."""
        temp_dir = self.work_dir / "segments"
        temp_dir.mkdir(exist_ok=True)

        # Gather all segments from each section
        script_segments: list[tuple[str, dict[str, Any]]] = []
        for section_id in sorted(script["sections"], key=int):
            section = script["sections"][section_id]
            for segment in section.get("segments", []):
                script_segments.append((section_id, segment))

        audio_segments: list[AudioSegment] = []
        for section_id, segment in tqdm(
            script_segments, desc="Generating audio segments"
        ):
            speaker = self.config.speakers[segment["speaker"]]
            text = segment["content"].replace("¡", "").replace("¿", "")
            content_hash = hashlib.md5(text.encode("utf-8")).hexdigest()
            segment_path = temp_dir / f"{section_id}_{segment['id']}_{content_hash}.mp3"
            audio_segment = generate_audio_segment(
                text, speaker, output_path=segment_path
            )
            audio_segments.append(audio_segment)
            if blank_duration := segment.get("blank_duration"):
                silence = AudioSegment.silent(duration=blank_duration * 1000)
                audio_segments.append(silence)

        podcast = AudioSegment.empty()
        for seg in audio_segments:
            podcast += seg
        podcast = normalize(podcast)
        return podcast
