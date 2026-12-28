"""Offline checks only, no ROS nodes or actuator interfaces."""
from robocar_runtime.core import ControlGuard


def run(speed, enabled_stage, delay=0, stop=2.64):
    g = ControlGuard()
    assert g.enable(True)
    x = peak = 0.
    for i in range(500):
        t = 10 + i*.1
        ns = int(t*1e9)
        if x >= stop:
            return x, peak, i*.1
        cmd = speed if x < 2.20 + delay*.30 else .1
        g.sprint_until = t+.15 if enabled_stage else 0
        assert g.receive((cmd,0.,0.,0.,0.,0.), ns, ns, t, 'base_link')
        v, w = g.step(True, ns, t, .1)
        assert 0 <= v <= speed and w == 0.
        peak = max(peak,v)
        x += v*.1
    raise AssertionError('no stop')


if __name__ == '__main__':
    assert run(.30,False)[1] == .1
    for target in (2.60,2.64,2.70,2.72):
        for lag in (0.,.1,.2,.3):
            x,peak,t=run(.30,True,lag,target)
            assert peak==.30 and abs(x-target)<.011
            print(f'axle at stop request={x:.3f} m, peak={peak:.2f} m/s, t={t:.1f} s')
    g=ControlGuard()
    g.enable(True)
    g.sprint_until=100.
    g.receive((.30,0.,0.,0.,0.,0.),10**9,10**9,1.,'base_link')
    assert g.step(True,2*10**9,2.,.1)==(0.,0.) and not g.enabled
    assert g.sprint_until==0.

    def limit(v, w, until):
        g = ControlGuard()
        assert g.enable(True)
        g.bump_until = until
        for i in range(12):
            t = 10 + i * .1
            ns = int(t*1e9)
            assert g.receive((v,0.,0.,0.,0.,w),ns,ns,t,'base_link')
            out = g.step(True,ns,t,.1)[0]
        g.disable()
        assert g.bump_until == 0.
        return out
    assert limit(.18,.035,12.) == .18
    assert limit(.18,.181,12.) == .10
    assert limit(.18,0.,10.4) == .10
    assert limit(.18,.2,12.) == .10
    assert limit(.30,0.,12.) == .10
    assert limit(.18,0.,0.) == .10
    assert limit(.18,0.,10.15) == .10
    print("Bump gate, expiry, turning and disable checks passed")


    def post_park(stage, v, w, fresh=True):
        g = ControlGuard()
        assert g.enable(True)
        for i in range(14):
            t = 10 + i * .10
            ns = int(t * 1e9)
            g.return_stage = stage
            g.return_until = t + .15 if fresh or i < 8 else g.return_until
            assert g.receive((v, 0., 0., 0., 0., w), ns, ns, t, 'base_link')
            out = g.step(True, ns, t, .10)[0]
        g.disable()
        assert g.return_until == 0 and g.return_stage is None
        return out

    for stage in ('INNER_TO_GATE', 'TO_FINISH'):
        assert post_park(stage, .17, .10) == .17
        assert post_park(stage, .17, .22) == .10
        assert post_park(stage, .17, .10, False) == .10
        assert post_park(stage, .18, 0.) == .10
        assert post_park(stage, .30, 0.) == .10
        assert post_park(stage, -.17, 0.) == -.10
    assert post_park('INNER_TO_GATE', .12, .28) == .12
    assert post_park('TO_FINISH', .12, .28) == .10
    for stage in ('PARK_REVERSE', 'PARK_DRIVE_IN', 'gate_wait', 'SLALOM_BOXES', 'operator'):
        assert post_park(stage, .17, .10) == .10
    print('Return speed, stage isolation, expiry, reverse and disable checks passed')
