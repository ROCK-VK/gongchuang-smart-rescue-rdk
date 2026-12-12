"""回中心点与对准重定位状态机 (CenterReturnFlow)。

逻辑流程：
1. SPIN_SEARCH: 原地自转搜寻 Center (地图中心点)；
2. 若自转满一圈 (360°) 未发现 Center，进入 ODOM_CENTER 用里程计导航回 (1500, 1500)；
3. 搜索或导航途中发现 Center 后，停车/居中并确认 0.5 秒，再由视觉接管逼近；逼近丢失 Center 后停车复判0.5秒，确认丢失则恢复转圈搜索；
4. APPROACH_CENTER: 视觉闭环逼近 Center；下沿到达画面最下沿后，再沿车头方向前进 250 mm 后停车；
5. ALIGN_SAFE: 原地转圈对准当前视觉选中的 SAFE_RED / SAFE_BLUE 或手选安全区：
   - 优先对准 Middle 隔栏中心；
   - 若无 Middle 则对准安全区中心点；
6. RELOCALIZE: 对准完成后下发重定位 (1500, 1500)，航向角跟随实际锁定的安全区 (蓝区 90° / 红区 270°)。
   SAFE/MIDDLE 初次锁定后若丢失，停车复判0.5秒，确认丢失则恢复旋转搜索。
"""

import math
from dataclasses import dataclass
try:
    from .green_flow import VisualPID, alignment_wz
    from .motion_geometry import field_delta_to_body, field_delta_to_velocity
except ImportError:
    from green_flow import VisualPID, alignment_wz
    from motion_geometry import field_delta_to_body, field_delta_to_velocity


@dataclass(frozen=True)
class CenterReturnObservation:
    odom_ok: bool
    x: float = 0.0
    y: float = 0.0
    yaw_deg: float = 0.0
    vision_ok: bool = False
    sequence: object = None
    # Center 目标
    center_visible: bool = False
    center_cx: float = 640.0
    center_bottom: float = 0.0  # 归一化下沿 (y2 / height)
    # 安全区目标 (SAFE_BLUE / SAFE_RED)
    safe_visible: bool = False
    safe_cx: float = 640.0
    safe_red_visible: bool = False
    safe_red_cx: float = 640.0
    safe_blue_visible: bool = False
    safe_blue_cx: float = 640.0
    # Middle 目标
    middle_visible: bool = False
    middle_cx: float = 640.0
    relocalize_result: dict | None = None


def wrap(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


class CenterReturnFlow:
    CENTER_TOLERANCE_MM = 80.0
    ALIGN_PX = 140.625
    BOTTOM_STOP_FRACTION = 0.95  # 中心点框下沿达到画面 95% 后，按里程计再前进 250mm
    CENTER_OVERSHOOT_MM = 250.0

    def __init__(self, target_zone: str | None = None, now: float = 0.0, *, vision_pid: bool = False):
        if target_zone not in (None, 'SAFE_BLUE', 'SAFE_RED'):
            raise ValueError(f"目标安全区必须为 SAFE_BLUE、SAFE_RED 或自动识别，收到 {target_zone}")
        self.target_zone = target_zone
        self.phase = 'SPIN_SEARCH'
        self.started = now
        self.deadline = 0.0
        self.last_seq = None
        # 自转累计角度跟踪
        self.turn_start_yaw: float | None = None
        self.last_yaw: float | None = None
        self.accumulated_turn: float = 0.0
        self.center_confirm_return_phase: str | None = None
        self.center_confirm_hold_until: float | None = None
        self.center_confirm_hold_start_seq = None
        self.center_confirm_hold_seen = False
        self.center_confirm_last_seq = None
        self.center_confirm_last_seen_at: float | None = None
        # 对准稳定计数
        self.stable: int = 0
        self.last_target_error: float = 0.0
        self.safe_alignment_locked: bool = False
        self.safe_alignment_source: str | None = None
        self.safe_target_missing_since: float | None = None
        self.center_target_missing_since: float | None = None
        self.relocalize_seq: int | None = None
        self.relocalize_deadline: float = 0.0
        self.center_overshoot_start: tuple[float, float, float] | None = None
        self.odom_waiting = False
        self.aim_pid = VisualPID(1.2, 0.18, 0.09) if vision_pid else None
        self._aim_context = None
        self._aim_used = False

    def mark_relocalize_sent(self, seq: int, now: float, timeout_s: float = 1.5) -> None:
        self.relocalize_seq = int(seq) & 0xFF
        self.relocalize_deadline = float(now) + max(0.1, float(timeout_s))
        self.phase = 'RELOCALIZE_PENDING'

    def mark_relocalize_retry(self, now: float, timeout_s: float = 1.5) -> None:
        self.relocalize_deadline = float(now) + max(0.1, float(timeout_s))

    def _begin_center_confirmation(self, return_phase: str, obs: CenterReturnObservation, now: float) -> None:
        self.phase = 'CENTER_CONFIRM_ALIGN'
        self.center_confirm_return_phase = return_phase
        self.center_confirm_hold_until = None
        self.center_confirm_hold_start_seq = None
        self.center_confirm_hold_seen = False
        self.center_confirm_last_seq = obs.sequence
        self.center_confirm_last_seen_at = float(now)
        self.stable = 0

    def _track_search_rotation(self, obs: CenterReturnObservation) -> None:
        if not obs.odom_ok or not math.isfinite(obs.yaw_deg):
            return
        if self.last_yaw is not None:
            self.accumulated_turn += abs(wrap(obs.yaw_deg - self.last_yaw))
        self.last_yaw = obs.yaw_deg

    def _resume_center_search(self, obs: CenterReturnObservation, angular: int):
        return_phase = self.center_confirm_return_phase
        self.center_confirm_return_phase = None
        self.center_confirm_hold_until = None
        self.center_confirm_hold_start_seq = None
        self.center_confirm_hold_seen = False
        self.center_confirm_last_seq = None
        self.center_confirm_last_seen_at = None
        if return_phase == 'SPIN_SEARCH':
            if obs.odom_ok and math.isfinite(obs.yaw_deg):
                self.last_yaw = obs.yaw_deg
            else:
                self.last_yaw = None
            if self.accumulated_turn >= 360.0:
                self.phase = 'ODOM_CENTER'
                return 'stop', f'转满 {self.accumulated_turn:.0f}° 仍未确认中心点，切换里程计回中心', 0, 0, 0
            self.phase = 'SPIN_SEARCH'
            return 'velocity', '中心候选未确认，恢复原地旋转搜索', 0, 0, angular
        self.phase = 'ODOM_CENTER'
        return 'wait', '中心候选未确认，恢复里程计回中心', 0, 0, 0

    def _aim_wz(self, now, obs, error, angular, source):
        if self.aim_pid is None:
            return alignment_wz(error, angular, self.ALIGN_PX)
        context = (self.phase, source)
        if context != self._aim_context:
            self.aim_pid.reset()
            self._aim_context = context
        self._aim_used = True
        return self.aim_pid.step(now, obs.sequence, error, self.ALIGN_PX, angular, minimum=12)

    def step(self, now: float, obs: CenterReturnObservation, forward_speed: int,
             lateral_speed: int, angular: int, *, diagonal_speed: int | None = None):
        self._aim_used = False
        result = self._step(now, obs, forward_speed, lateral_speed, angular, diagonal_speed)
        if self.aim_pid is not None and not self._aim_used:
            self.aim_pid.reset()
            self._aim_context = None
        return result

    def _step(self, now: float, obs: CenterReturnObservation, forward_speed: int,
              lateral_speed: int, angular: int, diagonal_speed: int | None = None):
        def out(kind, text, vx=0, vy=0, wz=0):
            return kind, vx, vy, wz, text

        odom_valid = (obs.odom_ok and all(math.isfinite(v) for v in
                                          (obs.x, obs.y, obs.yaw_deg)))
        phase_for_odom = self.phase[5:] if self.phase.startswith('WAIT_') else self.phase
        needs_odom = phase_for_odom in ('SPIN_SEARCH', 'ODOM_CENTER', 'CENTER_OVERSHOOT',
                                        'RELOCALIZE')
        # Visual approach needs no map data until the frame threshold is reached;
        # the fixed 250 mm overshoot then waits for a fresh pose.
        if (self.phase == 'APPROACH_CENTER' and obs.vision_ok and obs.center_visible
                and obs.center_bottom >= self.BOTTOM_STOP_FRACTION):
            needs_odom = True
        # A visible centre candidate can still be acquired with a brief ODOM gap.
        if self.phase == 'SPIN_SEARCH' and obs.vision_ok and obs.center_visible:
            needs_odom = False
        if needs_odom and not odom_valid:
            if not self.odom_waiting:
                self.odom_waiting = True
                return out('stop', '里程计暂时无效：停车一次并保留回中心步骤，等待新数据')
            return out('wait', '里程计暂时无效：回中心步骤保留，收到新数据后自动继续')
        self.odom_waiting = False

        # 1. 等待阶段
        if self.phase.startswith('WAIT_'):
            if now < self.deadline:
                return out('wait', '底盘停车等待稳定')
            self.phase = self.phase[5:]
            self.stable = 0
            self.last_seq = obs.sequence

        if self.phase == 'CENTER_LOSS_WAIT':
            if obs.vision_ok and obs.center_visible:
                self._begin_center_confirmation('SPIN_SEARCH', obs, now)
                return out('stop', '停车复判期间重新看到中心点，开始居中确认')
            missing_since = self.center_target_missing_since
            if missing_since is None or now - missing_since < 0.5:
                return out('wait', '中心点目标丢失，停车复判中（最长0.5秒）')
            self.center_target_missing_since = None
            self.phase = 'SPIN_SEARCH'
            self.accumulated_turn = 0.0
            self.last_yaw = obs.yaw_deg if obs.odom_ok and math.isfinite(obs.yaw_deg) else None
            return out('velocity', '中心点确认丢失，恢复旋转搜索', wz=angular)

        # 2. 原地自转找 Center
        if self.phase == 'SPIN_SEARCH':
            if obs.vision_ok and obs.center_visible:
                # 单帧候选先让车停住，居中并等待稳定确认后才开始逼近。
                self._track_search_rotation(obs)
                self._begin_center_confirmation('SPIN_SEARCH', obs, now)
                return out('stop', '发现中心点候选，停止转动并开始居中确认')
            else:
                if not obs.odom_ok or not math.isfinite(obs.yaw_deg):
                    return out('fault', '视觉转圈搜中心需要有效里程计航向；已停止，无法判断是否转满一圈')

                # 更新累计旋转角度
                if self.last_yaw is not None:
                    delta = wrap(obs.yaw_deg - self.last_yaw)  # 顺时针为正
                    self.accumulated_turn += abs(delta)
                self.last_yaw = obs.yaw_deg

                if self.accumulated_turn >= 360.0:
                    # 自转满一圈没找到，切换里程计回中心
                    self.phase = 'ODOM_CENTER'
                    return out('stop', f'原地自转 {self.accumulated_turn:.0f}° 未见中心点，切换里程计回中心')

                # 持续自转搜寻
                return out('velocity', f'原地自转搜寻中心点（已转 {self.accumulated_turn:.0f}°/360°）', wz=angular)

        # 3. 里程计回中心点 (1500, 1500)
        if self.phase == 'ODOM_CENTER':
            # 途中检查视觉接管
            if obs.vision_ok and obs.center_visible:
                self._begin_center_confirmation('ODOM_CENTER', obs, now)
                return out('stop', '里程计回中心途中发现中心候选，停车确认后再视觉接管')
            else:
                if not obs.odom_ok or not all(math.isfinite(v) for v in (obs.x, obs.y, obs.yaw_deg)):
                    return out('fault', '里程计数据无效，无法继续回中心')

                dx = 1500.0 - obs.x
                dy = 1500.0 - obs.y
                dist = math.hypot(dx, dy)
                if dist <= self.CENTER_TOLERANCE_MM:
                    self.phase = 'WAIT_ALIGN_SAFE'
                    self.deadline = now
                    return out('stop', f'里程计已到达中心附近（误差 {dist:.0f} mm），准备对准安全区')

                vx, vy = field_delta_to_velocity(dx, dy, obs.yaw_deg,
                                                 forward_speed, lateral_speed, diagonal_limit=diagonal_speed)
                return out('velocity', f'里程计导航回中心，剩余 {dist:.0f} mm',
                           vx, vy)

        # 4. 视觉闭环逼近中心点
        if self.phase in ('CENTER_CONFIRM_ALIGN', 'CENTER_CONFIRM_HOLD'):
            if self.center_confirm_return_phase == 'SPIN_SEARCH':
                self._track_search_rotation(obs)
            visible = obs.vision_ok and obs.center_visible
            if visible:
                self.center_confirm_last_seen_at = now
            elif self.phase == 'CENTER_CONFIRM_HOLD':
                if self.center_confirm_hold_until is not None and now >= self.center_confirm_hold_until:
                    kind, text, vx, vy, wz = self._resume_center_search(obs, angular)
                    return out(kind, text, vx, vy, wz)
                return out('wait', '保持当前方向观察中心点（最多等待 0.5 秒）')
            elif (self.center_confirm_last_seen_at is None
                  or now - self.center_confirm_last_seen_at >= 0.5):
                kind, text, vx, vy, wz = self._resume_center_search(obs, angular)
                return out(kind, text, vx, vy, wz)
            else:
                return out('wait', '中心点画面短暂丢失，原地等待确认')

            fresh = obs.sequence is not None and obs.sequence != self.center_confirm_last_seq
            error_x = obs.center_cx - 640.0
            if self.phase == 'CENTER_CONFIRM_ALIGN':
                if abs(error_x) > self.ALIGN_PX:
                    wz = self._aim_wz(now, obs, error_x, angular, 'Center')
                    return out('velocity', f'原地对准中心候选：偏差 {error_x:+.0f}px，不前进', wz=wz)
                self.phase = 'CENTER_CONFIRM_HOLD'
                self.center_confirm_hold_until = now + 0.5
                self.center_confirm_hold_start_seq = obs.sequence
                self.center_confirm_last_seq = obs.sequence
                self.center_confirm_hold_seen = False
                return out('stop', '中心候选已居中，停车观察 0.5 秒')

            if abs(error_x) > self.ALIGN_PX:
                self.phase = 'CENTER_CONFIRM_ALIGN'
                self.center_confirm_hold_seen = False
                wz = self._aim_wz(now, obs, error_x, angular, 'Center')
                return out('velocity', f'中心候选偏移，重新原地对准：{error_x:+.0f}px', wz=wz)
            if fresh:
                self.center_confirm_last_seq = obs.sequence
                self.center_confirm_hold_seen = True
            if self.center_confirm_hold_until is not None and now < self.center_confirm_hold_until:
                return out('wait', '原地停留确认中心点，观察时间 0.5 秒')
            if not self.center_confirm_hold_seen:
                kind, text, vx, vy, wz = self._resume_center_search(obs, angular)
                return out(kind, text, vx, vy, wz)
            self.phase = 'APPROACH_CENTER'
            self.center_confirm_return_phase = None
            self.center_confirm_hold_until = None
            self.center_confirm_hold_start_seq = None
            self.center_confirm_hold_seen = False
            self.center_confirm_last_seq = None
            self.center_confirm_last_seen_at = None
            self.stable = 0
            self.last_seq = obs.sequence

        if self.phase == 'APPROACH_CENTER':
            if not obs.vision_ok or not obs.center_visible:
                self.center_target_missing_since = now
                self.phase = 'CENTER_LOSS_WAIT'
                return out('stop', '中心点目标丢失，停车复判0.5秒')
            self.center_target_missing_since = None

            fresh = obs.sequence is not None and obs.sequence != self.last_seq
            if fresh:
                self.last_seq = obs.sequence

            error_x = obs.center_cx - 640.0
            self.last_target_error = error_x

            # 到达视觉下沿阈值后先停车，再用里程计补进 250mm。
            if obs.center_bottom >= self.BOTTOM_STOP_FRACTION:
                if not obs.odom_ok or not all(math.isfinite(v) for v in (obs.x, obs.y, obs.yaw_deg)):
                    return out('fault', '中心点已到画面下沿，但里程计无效，无法再前进 250 mm')
                self.center_overshoot_start = (obs.x, obs.y, obs.yaw_deg)
                self.phase = 'WAIT_CENTER_OVERSHOOT'
                self.deadline = now
                return out('stop', f'中心点下沿到达阈值（{obs.center_bottom*100:.1f}%），停车后再前进 250 mm')

            # 逼近控制：横向闭环居中，纵向前进
            wz = self._aim_wz(now, obs, error_x, angular, 'Center')
            vx = forward_speed if abs(error_x) <= 120.0 else round(forward_speed * 0.5)
            return out('velocity', f'视觉逼近中心点：偏差 {error_x:+.0f}px，下沿 {obs.center_bottom*100:.1f}%',
                       vx=vx, wz=wz)

        if self.phase == 'CENTER_OVERSHOOT':
            if not obs.odom_ok or not all(math.isfinite(v) for v in (obs.x, obs.y, obs.yaw_deg)):
                return out('fault', '中心点补进阶段里程计无效，已停止')
            if self.center_overshoot_start is None:
                return out('fault', '缺少中心点补进起始位姿，已停止')
            start_x, start_y, start_yaw = self.center_overshoot_start
            dx, dy = obs.x - start_x, obs.y - start_y
            progress, _ = field_delta_to_body(dx, dy, start_yaw)
            if progress >= self.CENTER_OVERSHOOT_MM:
                self.phase = 'WAIT_ALIGN_SAFE'
                self.deadline = now
                return out('stop', f'中心点下沿后已前进 {progress:.0f} mm，停车并准备对准安全区')
            if forward_speed <= 0:
                return out('fault', '补进速度必须大于零，已停止')
            yaw_error = wrap(start_yaw - obs.yaw_deg)
            wz = alignment_wz(yaw_error * 10.0, angular)
            return out('velocity',
                       f'中心点下沿后补进 {progress:.0f}/{self.CENTER_OVERSHOOT_MM:.0f} mm',
                       vx=forward_speed, wz=wz)

        # 5. 原地转圈对准安全区 (优先 Middle，其次安全区中心点)
        if self.phase == 'ALIGN_SAFE':
            # 未手选安全区时，在对准阶段用首次出现的颜色类锁定红/蓝侧，
            # 避免默认蓝区导致红区画面仍被重定位成蓝区航向。
            zone_visible = obs.vision_ok and obs.safe_visible
            zone_cx = obs.safe_cx
            safe_red_visible = obs.vision_ok and obs.safe_red_visible
            safe_blue_visible = obs.vision_ok and obs.safe_blue_visible
            middle_visible = obs.vision_ok and obs.middle_visible
            if self.target_zone is None:
                if safe_red_visible and safe_blue_visible:
                    if abs(obs.safe_red_cx - 640.0) <= abs(obs.safe_blue_cx - 640.0):
                        self.target_zone = 'SAFE_RED'
                        zone_cx = obs.safe_red_cx
                    else:
                        self.target_zone = 'SAFE_BLUE'
                        zone_cx = obs.safe_blue_cx
                    zone_visible = True
                elif safe_red_visible:
                    self.target_zone = 'SAFE_RED'
                    zone_visible = True
                    zone_cx = obs.safe_red_cx
                elif safe_blue_visible:
                    self.target_zone = 'SAFE_BLUE'
                    zone_visible = True
                    zone_cx = obs.safe_blue_cx
                else:
                    return out('velocity', '旋转搜寻红/蓝安全区以自动锁定目标', wz=angular)

            target_name = '蓝色安全区' if self.target_zone == 'SAFE_BLUE' else '红色安全区'
            target_visible = zone_visible or middle_visible
            if not self.safe_alignment_locked and not target_visible:
                # Keep searching until one frame identifies the selected safe zone or its divider.
                return out('velocity', f'旋转搜寻{target_name}及 Middle 隔离带', wz=angular if self.target_zone == 'SAFE_BLUE' else -angular)

            if not self.safe_alignment_locked:
                self.safe_alignment_locked = True
                self.safe_target_missing_since = None
                self.safe_alignment_source = 'middle' if middle_visible else 'safe'
                self.last_seq = obs.sequence
                source = 'Middle 隔栏中心' if middle_visible else f'{target_name}中心点'
                return out('stop', f'首帧发现{source}，锁定安全区目标并停止转圈')

            if not target_visible:
                self.stable = 0
                if self.safe_target_missing_since is None:
                    self.safe_target_missing_since = now
                    return out('stop', '已锁定安全区目标但当前帧丢失，停车复判0.5秒')
                missing_for = now - self.safe_target_missing_since
                if missing_for < 0.5:
                    return out('wait', f'安全区目标丢失复判中（{missing_for:.1f}/0.5秒）')
                self.safe_target_missing_since = None
                self.safe_alignment_locked = False
                self.safe_alignment_source = None
                return out('velocity', f'确认{target_name}丢失，继续旋转搜索',
                           wz=angular if self.target_zone == 'SAFE_BLUE' else -angular)

            self.safe_target_missing_since = None

            fresh = obs.sequence is not None and obs.sequence != self.last_seq
            if fresh:
                self.last_seq = obs.sequence

            # 确定瞄准中心点：优先 Middle，若无 Middle 则对准安全区中心
            if middle_visible and (self.safe_alignment_source == 'middle' or not zone_visible):
                aim_x = obs.middle_cx
                source = 'Middle 隔栏中心'
                self.safe_alignment_source = 'middle'
            else:
                aim_x = zone_cx
                source = f'{target_name}中心点'
                self.safe_alignment_source = 'safe'

            error_x = aim_x - 640.0
            if abs(error_x) <= self.ALIGN_PX:
                if fresh:
                    self.stable += 1
                if self.stable >= 2:
                    self.phase = 'RELOCALIZE'
                    return out('stop', f'{source}对准完成（偏差 {error_x:+.0f}px），准备重定位')
                return out('velocity', f'正在确认{source}对准（偏差 {error_x:+.0f}px）')

            self.stable = 0
            wz = self._aim_wz(now, obs, error_x, angular, source)
            return out('velocity', f'微调对准{source}（偏差 {error_x:+.0f}px）', wz=wz)

        # 6. 发送重定位
        if self.phase == 'RELOCALIZE':
            target_yaw = 270.0 if self.target_zone == 'SAFE_BLUE' else 90.0
            return out('relocalize', f'重定位到中心 (1500, 1500)，航向 {target_yaw:.1f}°')

        if self.phase == 'RELOCALIZE_PENDING':
            result = obs.relocalize_result
            if (isinstance(result, dict)
                    and result.get('command_seq') == self.relocalize_seq):
                status = int(result.get('status', -1))
                if status == 0:
                    self.phase = 'DONE'
                    return out('done', '收到 STM32 重定位成功回执')
                reason = int(result.get('reason', -1))
                reason_name = {
                    4: 'IMU采样或首次航向信息无效',
                    5: '当前场地协议未定义此拒绝码（检查固件版本）',
                    6: '重定位参数非法或同序号载荷冲突',
                    7: '场地协议未启用或缓存结果的里程版本已变化',
                }.get(reason, '未知原因')
                self.phase = 'RELOCALIZE_REJECTED'
                return out('relocalize_skipped',
                           f'STM32 拒绝重定位（status={status}, reason={reason}:{reason_name}）')
            if now >= self.relocalize_deadline:
                return out('retry_relocalize', '未收到匹配的 0x85 回执，使用原 SEQ 重发同一重定位帧')
            return out('wait', '已发送一次重定位请求，等待 STM32 0x85 回执')

        if self.phase == 'DONE':
            return out('done', '回中心点与重定位完成')

        return out('fault', f'未知阶段: {self.phase}')
