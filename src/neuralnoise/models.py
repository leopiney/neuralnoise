from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Discriminator, Field, Tag, model_validator

DEFAULT_LLM_MODEL = "openai:gpt-6.1-terra"
DEFAULT_VOICE_MODEL = "eleven_v4"

EpisodeFormat = Literal["conversation", "interview", "narrative"]
AudioFormat = Literal["wav", "mp3", "ogg"]
AUDIO_FORMATS: tuple[AudioFormat, ...] = ("wav", "mp3", "ogg")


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


DEVICE_DESCRIPTION = (
    "Torch device: auto (the GPU when there is one, else the CPU), cuda, cuda:1, "
    "mps or cpu"
)


class KokoroSpeakerSettings(BaseModel):
    """A Kokoro voice, spoken on this machine. Needs ``neuralnoise[kokoro]``; the
    model downloads from the Hugging Face Hub on first use."""

    provider: Literal["kokoro"]
    voice: str = Field(
        default="af_heart",
        description="Kokoro voice. Its first letter is the language: a (American "
        "English), b (British English), e, f, h, i, j, p or z. `nn voices --provider "
        "kokoro` lists them",
    )
    model_id: str = Field(
        default="hexgrad/Kokoro-82M", description="Hugging Face Hub model ID"
    )
    revision: str | None = Field(
        default=None, description="Branch, tag or commit of the model; main if unset"
    )
    speed: float = Field(default=1.0, gt=0.0, description="Below 1 speaks slower")
    device: str = Field(default="auto", description=DEVICE_DESCRIPTION)


class QwenSpeakerSettings(BaseModel):
    """A Qwen3-TTS CustomVoice speaker, spoken on this machine. Needs
    ``neuralnoise[qwen]``; the model downloads from the Hugging Face Hub on first use.
    """

    provider: Literal["qwen"]
    voice: str = Field(
        default="ryan",
        description="Qwen3-TTS speaker: aiden, dylan, eric, ono_anna, ryan, serena, "
        "sohee, uncle_fu or vivian. `nn voices --provider qwen` lists them",
    )
    model_id: str = Field(
        default="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        description="Hugging Face Hub model ID of a CustomVoice model, e.g. "
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    )
    revision: str | None = Field(
        default=None, description="Branch, tag or commit of the model; main if unset"
    )
    language: str = Field(
        default="auto",
        description="Language of the lines (english, spanish...); auto detects it",
    )
    instruct: str | None = Field(
        default=None,
        description="How to speak, e.g. 'Calm and warm'. Only 1.7B models take it",
    )
    device: str = Field(default="auto", description=DEVICE_DESCRIPTION)


def _provider(settings: Any) -> Any:
    # Configurations from before there were other providers leave it out.
    if isinstance(settings, dict):
        return settings.get("provider", "elevenlabs")
    return getattr(settings, "provider", None)


SpeakerSettings = Annotated[
    Annotated[ElevenLabsSpeakerSettings, Tag("elevenlabs")]
    | Annotated[KokoroSpeakerSettings, Tag("kokoro")]
    | Annotated[QwenSpeakerSettings, Tag("qwen")],
    Discriminator(_provider),
]
"""The voice of a speaker, by ``provider``: a type alias of a discriminated union, not
a class. An unknown provider fails to load with the list of the valid ones."""


class Speaker(BaseModel):
    name: str
    about: str

    settings: SpeakerSettings


class Show(BaseModel):
    name: str
    about: str
    language: str
    format: EpisodeFormat = Field(
        default="conversation",
        description="conversation: two hosts talk the topic through; interview: the "
        "first speaker interviews the second, an expert; narrative: a single "
        "narrator tells it",
    )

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


class AudioSettings(BaseModel):
    """Music and sound effects mixed around the voices. Paths are read relative to
    the folder ``nn`` runs in, in any format FFmpeg reads. A file takes precedence
    over a prompt."""

    intro: Path | None = Field(
        default=None, description="Music played before the first line"
    )
    outro: Path | None = Field(
        default=None, description="Music played after the last line"
    )
    intro_prompt: str | None = Field(
        default=None,
        description="Description of the intro music for the ElevenLabs Music API to "
        "compose, when `intro` is not set",
    )
    outro_prompt: str | None = Field(
        default=None,
        description="Description of the outro music for the ElevenLabs Music API to "
        "compose, when `outro` is not set",
    )
    composed_music_ms: int = Field(
        default=10_000,
        ge=3000,
        le=600_000,
        description="Length of the music composed from a prompt",
    )
    section_transition: Path | None = Field(
        default=None, description="Stinger played between two sections"
    )
    fade_in_ms: int = Field(
        default=1000, ge=0, description="Fade-in of the intro and outro music"
    )
    fade_out_ms: int = Field(
        default=2000, ge=0, description="Fade-out of the intro and outro music"
    )
    music_volume_db: float = Field(
        default=-6.0, description="Gain of the intro and outro music, in dB"
    )
    transition_volume_db: float = Field(
        default=-6.0, description="Gain of the section transition, in dB"
    )

    def check_files(self) -> None:
        """Raise ``FileNotFoundError`` naming the audio files that do not exist."""
        paths = (self.intro, self.outro, self.section_transition)
        if missing := [p for p in paths if p is not None and not p.is_file()]:
            raise FileNotFoundError(
                f"Audio files not found: {', '.join(str(path) for path in missing)}"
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
    audio: AudioSettings | None = Field(
        default=None, description="Intro and outro music and section transitions"
    )
    prompts_dir: Path | None = None

    @model_validator(mode="after")
    def _enough_speakers(self) -> "StudioConfig":
        needed = 1 if self.show.format == "narrative" else 2
        if len(self.speakers) < needed:
            raise ValueError(
                f"A {self.show.format} show needs at least {needed} speaker(s), "
                f"got {len(self.speakers)}"
            )
        return self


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
    speaker: str = Field(..., description="Key of the speaker in `speakers`")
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
