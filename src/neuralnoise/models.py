from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class VoiceSettings(BaseModel):
    stability: float = Field(..., ge=0.0, le=1.0)
    similarity_boost: float = Field(..., ge=0.0, le=1.0)
    style: float = Field(default=0.0, ge=0.0, le=1.0)
    speaker_boost: bool = Field(default=False)


class SpeakerSettings(BaseModel):
    voice_id: str

    provider: Literal["elevenlabs", "openai"] = "elevenlabs"
    voice_model: Literal["eleven_multilingual_v2", "tts-1", "tts-1-hd"] = (
        "eleven_multilingual_v2"
    )
    voice_settings: VoiceSettings | None = None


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


class StudioConfig(BaseModel):
    show: Show
    speakers: dict[str, Speaker]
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


class SharedContext(BaseModel):
    """State the agents share while writing the script."""

    content_summary: str | None = None
    content_analysis: ContentAnalysis | None = None
    execution_plans: str = ""
    current_section_index: int = 0
    section_scripts: dict[int, PodcastScript] = {}
    section_feedbacks: dict[int, list[str]] = {}
