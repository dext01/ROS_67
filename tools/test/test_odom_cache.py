import pytest
from odom_cache import Cache

def test_persistence(tmp_path):
    p = tmp_path / 'state'
    c = Cache(p, 'boot')
    result = dict(ok=True, target_m=.5, displacement_m=.53, forward_m=.529)
    c.save(result, 'config', 100, 90)
    for t in (101, 2000, 3699):
        assert Cache(p, 'boot').load('config', t, t-10) == (3700, result)
    assert c.load('config', 3700, 3690) == (0, None)
    assert c.load('config', 99, 89) == (0, None)
    assert c.load('config', 500, 10) == (0, None)
    assert Cache(p, 'new').load('config', 101, 91) == (0, None)
    assert c.load('changed', 101, 91) == (0, None)
    c.clear()
    assert c.load('config', 101, 91) == (0, None)
    with pytest.raises(ValueError):
        c.save(dict(ok=False), 'config', 101, 91)
    p.write_text('{')
    assert c.load('config', 101, 91) == (0, None)
