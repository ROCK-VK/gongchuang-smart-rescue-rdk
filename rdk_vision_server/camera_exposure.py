"""USB camera exposure controls; changing them does not reopen the stream."""
import os
import re
import subprocess
import threading

from runtime import ApiError


class CameraExposure:
    def __init__(self, device):
        self.device = device
        self.lock = threading.Lock()

    def _ctl(self, *args):
        if not self.device or not os.path.exists(self.device):
            raise ApiError(409, 'USB 摄像头未连接')
        try:
            return subprocess.run(['v4l2-ctl', '-d', self.device, *args], capture_output=True,
                                  text=True, check=True, timeout=2,
                                  env={**os.environ, 'LC_ALL': 'C'}).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            detail = (getattr(exc, 'stderr', None) or str(exc)).strip()[:150]
            raise ApiError(503, f'USB 摄像头曝光控制失败：{detail}') from exc

    @staticmethod
    def _parse(text):
        mode_match = re.search(r'^\s*(auto_exposure|exposure_auto)\s+0x[\da-f]+\s+\(menu\)\s*:\s*([^\n]+)\n((?:[^\S\n]*\d+: [^\n]*\n)*)', text, re.M)
        time_match = re.search(r'^\s*(exposure_time_absolute|exposure_absolute)\s+0x[\da-f]+\s+\(int\)\s*:\s*([^\n]+)', text, re.M)
        if not mode_match or not time_match:
            raise ApiError(409, '此 USB 摄像头没有手动曝光控件')
        options = {int(x) for x in re.findall(r'^\s*(\d+):', mode_match[3], re.M)}
        times = {key: int(value) for key, value in re.findall(r'(min|max|step|value)=(-?\d+)', time_match[2])}
        current = re.search(r'\bvalue=(\d+)', mode_match[2])
        if 1 not in options or not options.intersection({0, 3}) or len(times) != 4 or not current or times['step'] < 1:
            raise ApiError(409, '摄像头未提供可用的自动／手动曝光切换')
        mode = int(current[1])
        return ({'mode': 'auto' if mode in (0, 3) else 'manual', 'exposure': times['value'],
                 'minimum': times['min'], 'maximum': times['max'], 'step': times['step']},
                mode_match[1], time_match[1], mode, 3 if 3 in options else 0)

    def _read(self):
        return self._parse(self._ctl('--list-ctrls-menus'))

    def get(self):
        with self.lock:
            return self._read()[0]

    def set(self, body):
        mode, exposure = body.get('mode'), body.get('exposure')
        if mode not in ('auto', 'manual') or (mode == 'manual' and type(exposure) is not int):
            raise ApiError(400, '请选择自动曝光或填写整数手动曝光值')
        with self.lock:
            old, mode_name, exposure_name, old_mode, auto_mode = self._read()
            if mode == 'manual' and not (old['minimum'] <= exposure <= old['maximum']
                    and (exposure - old['minimum']) % old['step'] == 0):
                raise ApiError(400, '曝光值不在摄像头支持范围内')
            new_mode = (old_mode if old_mode in (0, 3) else auto_mode) if mode == 'auto' else 1
            try:
                if new_mode != old_mode:
                    self._ctl('--set-ctrl', f'{mode_name}={new_mode}')
                if mode == 'manual':
                    self._ctl('--set-ctrl', f'{exposure_name}={exposure}')
                actual = self._read()[0]
                if actual['mode'] != mode or (mode == 'manual' and actual['exposure'] != exposure):
                    raise ApiError(409, '摄像头没有确认所选曝光值')
                return actual
            except ApiError:
                try:
                    self._ctl('--set-ctrl', f'{mode_name}={old_mode}')
                    if old_mode == 1:
                        self._ctl('--set-ctrl', f"{exposure_name}={old['exposure']}")
                except ApiError:
                    raise ApiError(503, '设置曝光失败，且未能恢复原设置，请刷新读回状态') from None
                raise
