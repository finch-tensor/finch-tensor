from pathlib import Path

from finch.util import config, file_cache


def test_file_is_cached_once_complete(tmp_path):
    """Other processes never see a partly written file."""
    calls = []
    with config.set(data_path=str(tmp_path)):

        @file_cache(ext="txt", domain="test")
        def write(filename, text):
            Path(filename).write_text(text[:1])
            calls.append(list(tmp_path.glob("cache/*/test/*.txt")))
            Path(filename).write_text(text)

        paths = [write("hello"), write("hello")]
    assert calls == [[]]
    assert paths[0] == paths[1]
    assert paths[0].read_text() == "hello"
    assert list(paths[0].parent.iterdir()) == [paths[0]]
