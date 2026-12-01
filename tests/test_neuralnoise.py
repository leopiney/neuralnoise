import neuralnoise


def test_public_api_is_exported() -> None:
    assert set(neuralnoise.__all__) == {
        "aextract_content",
        "extract_content",
        "generate_podcast_episode",
        "PodcastStudio",
    }
    for name in neuralnoise.__all__:
        assert callable(getattr(neuralnoise, name))
