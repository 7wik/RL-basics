import pytest


def call_or_skip(fn, *args, **kwargs):
    """Call fn; skip the test (instead of failing) if it's still a TODO stub."""
    try:
        return fn(*args, **kwargs)
    except NotImplementedError:
        pytest.skip(f"{fn.__qualname__} not implemented yet")


@pytest.fixture
def todo():
    return call_or_skip
