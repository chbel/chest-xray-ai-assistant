import pytest

from cxr.results import END, START, replace_block


def test_replace_block_is_idempotent():
    readme = f"# Title\n{START}\nold\n{END}\nfooter\n"
    once = replace_block(readme, "new")
    assert "old" not in once and once.endswith("footer\n")
    assert replace_block(once, "new") == once


def test_missing_markers():
    with pytest.raises(ValueError):
        replace_block("# Title", "new")
