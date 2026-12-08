"""Intro and outro music and section transitions, mixed around the voices."""

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

from pydub import AudioSegment

from neuralnoise.models import AudioSettings
from neuralnoise.tts import compose_music

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ShowAudio:
    """The clips of an :class:`AudioSettings`, loaded and set to their volume."""

    intro: AudioSegment | None = None
    outro: AudioSegment | None = None
    transition: AudioSegment | None = None

    def _transitions(self, section_lengths: list[int]) -> list[bool]:
        """Whether the transition plays before each section: before every section
        with audio that follows another one."""
        flags, heard = [], False
        for length in section_lengths:
            flags.append(self.transition is not None and heard and length > 0)
            heard = heard or length > 0
        return flags

    def mix(self, voices: AudioSegment, section_lengths: list[int]) -> AudioSegment:
        """``voices`` between the intro and the outro, with the transition between
        its sections, whose lengths in milliseconds are ``section_lengths``."""
        episode = voices
        if self.transition is not None:
            episode, start = AudioSegment.empty(), 0
            flags = self._transitions(section_lengths)
            for length, transition in zip(section_lengths, flags, strict=True):
                if transition:
                    episode += self.transition
                episode += voices[start : start + length]
                start += length
            # Rounding to milliseconds can leave the last frames out of the slices.
            episode += voices[start:]
        if self.intro is not None:
            episode = self.intro + episode
        if self.outro is not None:
            episode += self.outro
        return episode

    def chapter_lengths(self, section_lengths: list[int]) -> list[int]:
        """The length of the chapter of each section in the mixed episode: the intro
        opens the first one, a transition the one it plays before, and the outro
        closes the last one."""
        flags = self._transitions(section_lengths)
        lengths = [
            length + (len(self.transition) if transition and self.transition else 0)
            for length, transition in zip(section_lengths, flags, strict=True)
        ]
        if lengths and self.intro is not None:
            lengths[0] += len(self.intro)
        if lengths and self.outro is not None:
            lengths[-1] += len(self.outro)
        return lengths


def _fade(clip: AudioSegment, fade_in_ms: int, fade_out_ms: int) -> AudioSegment:
    # A fade longer than the clip would run past its end.
    faded: AudioSegment = clip.fade_in(min(fade_in_ms, len(clip)))
    return faded.fade_out(min(fade_out_ms, len(clip)))


def _composed(prompt: str, length_ms: int, music_dir: Path) -> Path:
    """The music ElevenLabs composes from ``prompt``, cached in ``music_dir`` so a
    re-run does not pay for it again."""
    key = hashlib.md5(f"{length_ms}:{prompt}".encode()).hexdigest()
    path = music_dir / f"{key}.mp3"
    if not path.exists():
        music_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(compose_music(prompt, length_ms))
    return path


def load_show_audio(settings: AudioSettings | None, music_dir: Path) -> ShowAudio:
    """Load the clips of ``settings``: each from its file, or else composed from its
    prompt, with music composed before cached in ``music_dir``."""
    if settings is None:
        return ShowAudio()
    settings.check_files()

    def load(path: Path | None, gain_db: float) -> AudioSegment | None:
        return None if path is None else AudioSegment.from_file(path) + gain_db

    def music(path: Path | None, prompt: str | None) -> AudioSegment | None:
        if path is not None and prompt:
            logger.warning("Playing %s instead of composing %r", path, prompt)
        elif prompt:
            path = _composed(prompt, settings.composed_music_ms, music_dir)
        clip = load(path, settings.music_volume_db)
        if clip is None:
            return None
        return _fade(clip, settings.fade_in_ms, settings.fade_out_ms)

    return ShowAudio(
        intro=music(settings.intro, settings.intro_prompt),
        outro=music(settings.outro, settings.outro_prompt),
        transition=load(settings.section_transition, settings.transition_volume_db),
    )
