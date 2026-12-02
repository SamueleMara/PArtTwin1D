"""T05: partial resets leave the other environments untouched."""
from .conftest import requires_gpu, run_check


@requires_gpu
def test_partial_reset_isolated():
    r = run_check("partial_reset")
    bad = [k for k, v in r.items() if v is not True]
    assert not bad, r
