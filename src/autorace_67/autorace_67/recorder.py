"""Запись кадров камеры и «чёрный ящик» для разбора заезда. Без ROS.

Зачем. 26 декабря rosbag писал только лидар, одометрию и команды. Ни один отказ того дня
нельзя было посмотреть глазами камеры, а регламент требует запись камеры, лидара и команд.

Как. Узел уже держит кадр в памяти, поэтому второй подписчик на 900-килобайтные кадры
не нужен. Кадр кладётся в короткую очередь, отдельный поток сжимает его в JPEG и пишет
на диск. Если диск не успевает, кадры пропускаются и считаются. Любая ошибка записи
выключает запись и никогда не попадает в управление.
"""
from collections import deque
import csv
import json
import os
import queue
import threading
import time

import cv2


class FrameRecorder:
    def __init__(self, directory, fps=10.0, quality=80, ring_s=6.0, ring_fps=5.0, log=None):
        self.directory = directory or ''
        self.enabled = bool(self.directory)
        self.period = 1.0 / max(0.5, float(fps))
        self.quality = int(quality)
        self.log = log or (lambda text: None)
        self.ring = deque(maxlen=max(1, int(ring_s * ring_fps)))
        self.ring_period = 1.0 / max(0.5, float(ring_fps))
        self._next_ring = self._next_file = -1e9
        self.written = self.dropped = 0
        self.error = None
        self._queue = queue.Queue(maxsize=12)
        self._thread = None
        self._index = None
        self._seq = 0
        self._post = None          # (каталог, до какого времени, счётчик): кадры после остановки
        if self.enabled:
            try:
                os.makedirs(os.path.join(self.directory, 'camera'), exist_ok=True)
                self._index = open(os.path.join(self.directory, 'frames.csv'), 'w', newline='')
                self._csv = csv.writer(self._index)
                self._csv.writerow(['seq', 'stamp_s', 'stage', 'lane_error', 'v_cmd', 'w_cmd',
                                    'v_odom', 'file'])
                self._start_worker()
            except OSError as exc:
                self._fail(exc)

    def _start_worker(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._work, daemon=True)
            self._thread.start()

    @staticmethod
    def _due(previous, stamp_s, period):
        """Следующий срок: держим ритм, а после паузы начинаем от текущего кадра."""
        return previous + period if stamp_s - previous < period else stamp_s + period

    def _fail(self, exc):
        self.enabled = False
        self.error = str(exc)
        self.log(f'Запись камеры выключена: {exc}')

    def push(self, frame, stamp_s, stage='', lane_error=None, command=(0.0, 0.0), v_odom=0.0,
             to_file=True):
        """Вызывается из обработчика кадра. Не блокирует и не бросает исключений.

        to_file=False: кадр идёт только в кольцо «чёрного ящика», на диск не пишется.
        Так простой между заездами не занимает место на карте.
        """
        try:
            # Расписание по «следующему сроку», а не по разности с прошлым кадром: так при
            # камере 15 или 30 Гц средняя частота записи равна заданной, а не половине.
            if stamp_s + 1e-6 >= self._next_ring:
                self._next_ring = self._due(self._next_ring, stamp_s, self.ring_period)
                self.ring.append((stamp_s, stage, frame))
                if self._post is not None:
                    # Несколько секунд после остановки дописываются в тот же каталог.
                    folder, until, count = self._post
                    if stamp_s <= until:
                        self._post = (folder, until, count + 1)
                        try:
                            self._queue.put_nowait(('after', os.path.join(
                                folder, f'after_{count:03d}_{stamp_s:.2f}.jpg'), frame))
                        except queue.Full:
                            self.dropped += 1
                    else:
                        self._post = None
            if not self.enabled or not to_file or stamp_s + 1e-6 < self._next_file:
                return
            self._next_file = self._due(self._next_file, stamp_s, self.period)
            self._seq += 1
            item = ('run', self._seq, stamp_s, stage, lane_error, command, v_odom, frame)
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                self.dropped += 1
        except Exception as exc:  # noqa: BLE001 - запись не должна влиять на управление
            self._fail(exc)

    def _work(self):
        params = [cv2.IMWRITE_JPEG_QUALITY, self.quality]
        while True:
            item = self._queue.get()
            if item is None:
                return
            if item[0] == 'after':
                try:
                    cv2.imwrite(item[1], item[2], [cv2.IMWRITE_JPEG_QUALITY, 85])
                except Exception as exc:  # noqa: BLE001
                    self.log(f'Чёрный ящик не дописан: {exc}')
                continue
            _, seq, stamp, stage, error, command, v_odom, frame = item
            try:
                name = f'camera/{seq:06d}.jpg'
                ok, data = cv2.imencode('.jpg', frame, params)
                if not ok:
                    raise OSError('JPEG encode failed')
                with open(os.path.join(self.directory, name), 'wb') as handle:
                    handle.write(data.tobytes())
                self._csv.writerow([seq, f'{stamp:.3f}', stage, '' if error is None else f'{error:.4f}',
                                    f'{command[0]:.3f}', f'{command[1]:.3f}', f'{v_odom:.3f}', name])
                if seq % 10 == 0:
                    self._index.flush()
                self.written += 1
            except Exception as exc:  # noqa: BLE001
                self._fail(exc)
                return

    def dump(self, reason, detail=None, directory=None, after_s=4.0):
        """Сохранить последние секунды перед остановкой и after_s секунд после неё.

        Возвращает каталог или None. Кадры пишет отдельный поток, вызывающий не ждёт диска.
        """
        base = directory or self.directory
        if not base:
            return None
        try:
            frames = list(self.ring)
            stamp = time.strftime('%Y%m%d_%H%M%S')
            safe = ''.join(c if c.isalnum() or c in '-_' else '_' for c in str(reason))[:40]
            out = os.path.join(base, f'stop_{stamp}_{safe}')
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, 'detail.json'), 'w', encoding='utf-8') as handle:
                json.dump(detail or {}, handle, ensure_ascii=False, indent=1, default=str)

            def write():
                try:
                    # Flush the diagnostic and newest image first. Power loss
                    # can otherwise leave only empty files on the SD card.
                    def sync_path(path):
                        fd = os.open(path, os.O_RDONLY)
                        try:
                            os.fsync(fd)
                        except OSError as exc:
                            self.log(f'Не удалось подтвердить запись {path}: {exc}')
                        finally:
                            os.close(fd)
                    sync_path(os.path.join(out, 'detail.json'))
                    sync_path(out)
                    sync_path(base)
                    for i in reversed(range(len(frames))):
                        t, stage, frame = frames[i]
                        name = os.path.join(out, f'{i:03d}_{t:.2f}.jpg')
                        if not cv2.imwrite(name, frame, [cv2.IMWRITE_JPEG_QUALITY, 85]):
                            raise OSError('blackbox JPEG write failed')
                        sync_path(name)
                        if i == len(frames)-1:
                            sync_path(out)
                    sync_path(out)
                except Exception as exc:  # noqa: BLE001
                    self.log(f'Чёрный ящик не дописан: {exc}')
            threading.Thread(target=write, daemon=True).start()
            if after_s > 0 and frames:
                self._start_worker()
                self._post = (out, frames[-1][0] + after_s, 0)
            return out
        except Exception as exc:  # noqa: BLE001
            self.log(f'Чёрный ящик не записан: {exc}')
            return None

    def idle(self):
        """Очередь записи пуста (для тестов и для аккуратного завершения)."""
        return self._queue.empty()

    def status(self):
        return dict(enabled=self.enabled, written=self.written, dropped=self.dropped,
                    error=self.error, directory=self.directory)

    def close(self):
        if self._thread is not None:
            try:
                self._queue.put(None, timeout=0.5)
                self._thread.join(timeout=2.0)
            except Exception:  # noqa: BLE001
                pass
        if self._index is not None:
            try:
                self._index.flush()
                self._index.close()
            except OSError:
                pass
