"""Диагностика «команда есть, а робот стоит». Без ROS. Ничем не управляет.

26 декабря после каждой паузы робот стоял 1,5–5,7 с, а в 17:44 так и не тронулся. По записи
на Mac нельзя было понять, где терялась команда. Здесь три случая разделены явно:

  resume_no_output        миссия просит ехать, но на выходе runtime (/ap/cmd_vel) команды нет:
                          возобновление после паузы не закончено или runtime молчит;
  command_without_motion  команда видна в /ap/cmd_vel, а одометрия стоит: привод не тронулся
                          (не хватает тяги, Safety, питание, механика) или одометрия не идёт;
  ok                      робот едет или ехать не просили.

Событие выдаётся один раз на эпизод, когда простой дольше after_s, и ещё раз, когда робот
поехал (с длительностью простоя). Останавливать робот по этим признакам модуль не умеет.
"""

CODE_RU = {
    'resume_no_output': 'миссия просит ехать, а на выходе runtime команды нет',
    'command_without_motion': 'в /ap/cmd_vel есть команда, одометрия не показывает движения',
}


class MotionWatch:
    def __init__(self, after_s=1.0, still_mps=0.012, still_rps=0.04, stale_s=0.5):
        self.after_s, self.still_mps, self.still_rps, self.stale_s = after_s, still_mps, still_rps, stale_s
        self.since = None          # с какого момента просят ехать, а робот стоит
        self.code = None           # код текущего эпизода после порога
        self.episodes = 0
        self.worst_s = 0.0
        self.last = {}

    def update(self, now_s, wanted, ap_command, ap_age_s, v_odom, w_odom):
        """wanted: (v, w) миссии, ap_command: последняя (v, w) из /ap/cmd_vel или None.

        Возвращает None или событие dict(code=..., ...) для журнала.
        """
        asked = abs(wanted[0]) >= 0.03 or abs(wanted[1]) >= 0.10
        still = abs(v_odom) < self.still_mps and abs(w_odom) < self.still_rps
        if not asked or not still:
            event = None
            if self.code is not None:
                waited = now_s - self.since
                self.worst_s = max(self.worst_s, waited)
                event = dict(code='moving_again' if asked else 'command_withdrawn', after=self.code,
                             waited_s=round(waited, 2))
            self.since = self.code = None
            self.last = dict(state='ok')
            return event
        if self.since is None:
            self.since = now_s
        waited = now_s - self.since
        delivered = (ap_command is not None and ap_age_s is not None and ap_age_s <= self.stale_s
                     and (abs(ap_command[0]) >= 0.02 or abs(ap_command[1]) >= 0.05))
        code = 'command_without_motion' if delivered else 'resume_no_output'
        self.last = dict(state=code, waited_s=round(waited, 2), wanted=[round(wanted[0], 3), round(wanted[1], 3)],
                         ap_command=None if ap_command is None else [round(ap_command[0], 3), round(ap_command[1], 3)],
                         ap_age_s=None if ap_age_s is None else round(ap_age_s, 2))
        if waited < self.after_s or code == self.code:
            return None
        first = self.code is None
        self.code = code
        if first:
            self.episodes += 1
        return dict(self.last, code=code, text=CODE_RU[code])

    def snapshot(self):
        return dict(self.last, episodes=self.episodes, worst_s=round(self.worst_s, 2))
