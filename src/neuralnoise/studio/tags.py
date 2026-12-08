"""ID3 tags that podcast hosts and apps read from an MP3 episode."""

from pathlib import Path

from mutagen.id3 import CHAP, COMM, CTOC, TIT2, CTOCFlags
from mutagen.mp3 import MP3

from neuralnoise.models import ShowNotes


def tag_mp3(path: Path, notes: ShowNotes, section_lengths: list[int]) -> None:
    """Write the title, description and chapters of ``notes`` to the MP3 at ``path``.

    Chapter ``n`` spans section ``n``, whose length in milliseconds is
    ``section_lengths[n]``; chapters without a section are left out.
    """
    audio = MP3(path)
    if audio.tags is None:
        audio.add_tags()
    tags = audio.tags
    tags.add(TIT2(encoding=3, text=notes.title))
    tags.add(COMM(encoding=3, lang="eng", desc="", text=notes.description))

    element_ids = []
    start = 0
    for number, (title, length) in enumerate(
        zip(notes.chapters, section_lengths, strict=False), 1
    ):
        element_id = f"chp{number}"
        element_ids.append(element_id)
        tags.add(
            CHAP(
                element_id=element_id,
                start_time=start,
                end_time=start + length,
                sub_frames=[TIT2(encoding=3, text=title)],
            )
        )
        start += length
    if element_ids:
        tags.add(
            CTOC(
                element_id="toc",
                flags=CTOCFlags.TOP_LEVEL | CTOCFlags.ORDERED,
                child_element_ids=element_ids,
                sub_frames=[TIT2(encoding=3, text=notes.title)],
            )
        )
    # ID3v2.3, which more podcast apps read than v2.4.
    audio.save(v2_version=3)
