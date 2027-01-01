"""Small helpers shared across the project."""

from __future__ import annotations

import contextlib
import io


@contextlib.contextmanager
def quiet():
    """Silence stdout/stderr of chatty third-party downloads. Exceptions still propagate."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield
