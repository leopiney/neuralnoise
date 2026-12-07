"""Intro and outro music and section transitions, mixed around the voices."""

import functools
import itertools
from dataclasses import dataclass
from pathlib import Path

from pydub import AudioSegment

from neuralnoise.models import AudioSettings


@dataclass(frozen=True, slots=True)
class ShowAudio:
    """The clips of an :class:`AudioSettings`, loaded and set to their volume."""

    intro: AudioSegment | None = None
    outro: AudioSegment | None = None
    transition: AudioSegment | None = None

    def mix(self, voices: AudioSegment, section_starts: list[int]) -> AudioSegment:
        """``voices`` between the intro and the outro, with the transition played
        at each of ``section_starts`` (positions in ``voices``, in milliseconds)."""
        episode = self.intro or AudioSegment.empty()
        if self.transition is None:
            episode += voices
        else:
            cuts = [0, *section_starts, len(voices)]
            parts = [voices[start:end] for start, end in itertools.pairwise(cuts)]
            episode += functools.reduce(lambda a, b: a + self.transition + b, parts)
        return episode + (self.outro or AudioSegment.empty())


def _fade(clip: AudioSegment, fade_in_ms: int, fade_out_ms: int) -> AudioSegment:
    # A fade longer than the clip would run past its end.
    faded: AudioSegment = clip.fade_in(min(fade_in_ms, len(clip)))
    return faded.fade_out(min(fade_out_ms, len(clip)))


def load_show_audio(settings: AudioSettings | None) -> ShowAudio:
    """Load the clips of ``settings``. Fails before any of them is read if a file is
    missing, so a typo does not cost a whole run of TTS calls."""
    if settings is None:
        return ShowAudio()
    settings.check_files()

    def load(path: Path | None, gain_db: float) -> AudioSegment | None:
        return None if path is None else AudioSegment.from_file(path) + gain_db

    def music(path: Path | None) -> AudioSegment | None:
        clip = load(path, settings.music_volume_db)
        if clip is None:
            return None
        return _fade(clip, settings.fade_in_ms, settings.fade_out_ms)

    return ShowAudio(
        intro=music(settings.intro),
        outro=music(settings.outro),
        transition=load(settings.section_transition, settings.transition_volume_db),
    )
