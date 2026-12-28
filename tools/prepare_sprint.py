"""Generate an isolated, version-pinned runtime overlay for Robocar 10."""
from hashlib import sha256
from pathlib import Path
import sys


def prepare(src, dest):
    src, dest = Path(src), Path(dest)
    def verified(name, digest):
        data = (src/name).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise RuntimeError(f"Unknown runtime version: {name}. Keeping stock limits.")
        return data.decode()
    core = verified('core.py','d3663defc70b15af1722ae72bcad029394e19f7c460f3711912c7a7d229cbad0')
    runtime = verified('runtime.py','db15936552171adf53551e860f810b78d51f249dd2ddac9e4c2531630671aaf9')
    core = core.replace('        self.enabled = False', '        self.sprint_until = 0.0\n        self.bump_until = 0.0\n        self.return_until = 0.0\n        self.return_stage = None\n        self.enabled = False')
    core = core.replace('        targets = (max(-0.1, min(0.1, v)),', '''        # Only the straight controller requests exactly 0.30 m/s.
        sprint = mono < self.sprint_until and abs(v-.30) < 1e-6 and abs(w) <= .24
        bump = mono < self.bump_until and abs(v-.18) < 1e-6 and abs(w) <= .18
        return_live = mono < self.return_until
        straight = (return_live and self.return_stage in ('INNER_TO_GATE', 'TO_FINISH')
                    and .10 < v <= .17 and abs(w) <= .21)
        bend = (return_live and self.return_stage == 'INNER_TO_GATE'
                and .10 < v <= .12 and abs(w) <= .29)
        forward_limit = .30 if sprint else (.18 if bump else .10)
        if straight or bend:
            forward_limit = .17 if straight else .12
        targets = (max(-0.1, min(forward_limit, v)),''')
    runtime = runtime.replace('        self.guard = ControlGuard()', '''        self.guard = ControlGuard()
        from std_msgs.msg import String
        self.create_subscription(String, '/lane_control/stage', self.on_track_stage, 1)
        self.get_logger().info('Robocar10 sprint overlay: sprint 0.30, straight bumps 0.18, return 0.17/0.12, default 0.10')''')
    runtime = runtime.replace('    def tick(self):','''    def on_track_stage(self, msg):
        sprint = msg.data == 'SPRINT_STRIPES' and self.guard.enabled
        expiry = time.monotonic()+.15
        self.guard.sprint_until = expiry if sprint else 0.
        self.guard.bump_until = expiry if msg.data == 'BUMPS_ZIGZAG' and self.guard.enabled else 0.
        returning = self.guard.enabled and msg.data in ('INNER_TO_GATE', 'TO_FINISH')
        self.guard.return_stage = msg.data if returning else None
        self.guard.return_until = expiry if returning else 0.

    def tick(self):''')
    dest.mkdir(parents=True,exist_ok=True)
    for name,text in [('__init__.py',''),('core.py',core),('runtime.py',runtime)]:
        compile(text,name,'exec')
        (dest/name).write_text(text)


if __name__ == '__main__':
    import robocar_runtime.core
    prepare(Path(robocar_runtime.core.__file__).parent, sys.argv[1])
