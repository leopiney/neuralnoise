from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Discriminator, Field, Tag

DEFAULT_LLM_MODEL = "openai:gpt-6.1-terra"
DEFAULT_VOICE_MODEL = "eleven_v4"


class VoiceSettings(BaseModel):
    """ElevenLabs voice settings. A setting left out is not sent, so the voice keeps
    its own; Eleven v4 takes only ``stability`` and ``similarity_boost``."""

    stability: float = Field(..., ge=0.0, le=1.0)
    similarity_boost: float = Field(..., ge=0.0, le=1.0)
    style: float | None = Field(default=None, ge=0.0, le=1.0)
    use_speaker_boost: bool | None = None


class ElevenLabsSpeakerSettings(BaseModel):
    """An ElevenLabs voice. The API key is read from ``ELEVENLABS_API_KEY``."""

    provider: Literal["elevenlabs"] = "elevenlabs"
    voice_id: str
    voice_model: str = Field(
        default=DEFAULT_VOICE_MODEL,
        description="ElevenLabs model ID: eleven_v4, eleven_v4_turbo, eleven_v3...",
    )
    voice_settings: VoiceSettings | None = None


class PiperSpeakerSettings(BaseModel):
    """A Piper voice, spoken offline on this machine. Needs ``neuralnoise[piper]``."""

    provider: Literal["piper"]
    model_path: Path = Field(
        ...,
        description="The voice's .onnx file, with its .onnx.json config beside it. "
        "`python -m piper_tts.download_voices en_US-lessac-medium` downloads one",
    )
    speaker_id: int | None = Field(
        default=None, description="Speaker of a multi-speaker voice"
    )
    length_scale: float | None = Field(
        default=None, gt=0.0, description="Pace: below 1 speaks faster, above 1 slower"
    )


def _provider(settings: Any) -> Any:
    # Configurations from before there were other providers leave it out.
    if isinstance(settings, dict):
        return settings.get("provider", "elevenlabs")
    return getattr(settings, "provider", None)


SpeakerSettings = Annotated[
    Annotated[ElevenLabsSpeakerSettings, Tag("elevenlabs")]
    | Annotated[PiperSpeakerSettings, Tag("piper")],
    Discriminator(_provider),
]
"""The voice of a speaker, by ``provider``. An unknown provider fails to load."""


class Speaker(BaseModel):
    name: str
    about: str

    settings: SpeakerSettings


class Show(BaseModel):
    name: str
    about: str
    language: str

    min_segments: int = 4
    max_segments: int = 10


class Sponsor(BaseModel):
    name: str
    about: str
    call_to_action: str = Field(
        ..., description="What the hosts ask listeners to do, e.g. a URL or promo code"
    )


class LLMSettings(BaseModel):
    """The LLMs the agents run on, as any-llm model names: ``<provider>:<model>``."""

    model: str = DEFAULT_LLM_MODEL
    agent_models: dict[str, str] = Field(
        default_factory=dict,
        description="Model of an agent, by agent name, instead of `model`",
    )


class StudioConfig(BaseModel):
    show: Show
    speakers: dict[str, Speaker]
    llm: LLMSettings = LLMSettings()
    describe_media: bool = Field(
        default=True,
        description="Have the MediaDescriberAgent describe the images and videos of "
        "the web pages. Its model must accept images. False leaves them out",
    )
    sponsors: list[Sponsor] = []
    prompts_dir: Path | None = None


class ContentSegment(BaseModel):
    topic: str
    duration: float  # in minutes
    discussion_points: list[str]


class ContentAnalysis(BaseModel):
    title: str
    summary: str
    key_points: list[str]
    tone: str
    target_audience: str
    potential_segments: list[ContentSegment]
    controversial_topics: list[str]


class ScriptSegment(BaseModel):
    id: int
    speaker: Literal["speaker1", "speaker2"]
    content: str
    type: Literal["narrative", "reaction", "question"]
    blank_duration: float | None = Field(
        None, description="Time in seconds for silence after speaking"
    )


class PodcastScript(BaseModel):
    section_id: int
    section_title: str
    segments: list[ScriptSegment]


class ShowNotes(BaseModel):
    """Episode notes the PostProducerAgent writes for podcast apps and websites."""

    title: str
    description: str
    chapters: list[str] = Field(..., description="One chapter title per section")
    key_takeaways: list[str]
    tags: list[str]

    def to_markdown(self) -> str:
        def bullets(items: list[str]) -> str:
            return "\n".join(f"- {item}" for item in items)

        chapters = "\n".join(f"{n}. {c}" for n, c in enumerate(self.chapters, 1))
        return (
            f"# {self.title}\n\n{self.description}\n\n"
            f"## Chapters\n\n{chapters}\n\n"
            f"## Key takeaways\n\n{bullets(self.key_takeaways)}\n\n"
            f"Tags: {', '.join(self.tags)}\n"
        )


class SharedContext(BaseModel):
    """State the agents share while writing the script."""

    content_summary: str | None = None
    content_facts: list[str] = []
    content_analysis: ContentAnalysis | None = None
    execution_plans: str = ""
    current_section_index: int = 0
    section_scripts: dict[int, PodcastScript] = {}
    section_feedbacks: dict[int, list[str]] = {}
    show_notes: ShowNotes | None = None
