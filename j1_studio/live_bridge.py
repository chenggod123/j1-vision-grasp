"""Read-only telemetry publisher/receiver. UDP loopback only; no serial access."""
import json
import math
import socket
import time
import uuid

ADDRESS = ('127.0.0.1', 47631)
VERSION = 2


def vector(mapping):
    if mapping is None:
        return None
    result = []
    for i in range(6):
        n = mapping.get(i, mapping.get(str(i)))
        if not isinstance(n, (int, float)) or not 0 <= n <= 3000:
            return None
        result.append(int(n))
    return result


def finite_xy(value):
    if isinstance(value, (tuple, list)) and len(value) == 2:
        try:
            xy = [float(n) for n in value]
            if all(math.isfinite(n) for n in xy):
                return xy
        except (TypeError, ValueError, OverflowError):
            pass
    return None


def plan_summary(log):
    """Read the exact accepted plan from the controller log, never recompute IK."""
    plan = log.get('plan')
    if not isinstance(plan, dict):
        return None
    segments = plan['segments']
    approach = int(log.get('high_approach_plan', {}).get('commands', 0))
    rows = [item for items in segments.values() for item in items]
    # Limit datagram size; keep the summary even for exceptionally long plans.
    poses = [vector(item.get('pose')) for item in rows] if len(rows) <= 512 else []
    if any(v is None for v in poses):
        poses = []
    start = vector(log.get('after_high_approach_prad'))
    if poses and start is not None:
        poses.insert(0, start)
    return dict(drop=finite_xy(plan.get('xy_drop_nominal_mm')),
                batches=len(rows), approach_batches=approach,
                duration_ms=sum(int(item['duration_ms']) for item in rows),
                pick_z_mm=plan.get('pick_z_mm'), place_z_mm=plan.get('place_z_mm'),
                max_step=plan.get('max_adjacent_pwm_delta_us'),
                min_tip=plan.get('min_estimated_finger_tip_z_mm'),
                stage_counts={stage:len(items) for stage,items in segments.items()},
                poses=poses)


class Publisher:
    def __init__(self, send=None):
        self.session = uuid.uuid4().hex
        self.seq = 0
        self.sock = None
        if send is None:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setblocking(False)
            self.send = lambda payload: self.sock.sendto(payload, ADDRESS)
        else:
            self.send = send
        self.reset_cycle(None, None)

    def reset_cycle(self, cycle, key):
        self.cycle, self.key = cycle, key
        self.started = time.monotonic()
        self.sent_count = 0
        self.command = None
        self.prad = None
        self.display = None
        self.source = None
        self.stage = 'HOME'
        self.readbacks = set()
        self.last_meta = None
        self.target = None
        self.target_source = None
        self.plan = None
        self.plan_ref = None
        self.status = 'WAITING'
        self.error = ''

    def emit(self, kind):
        self.seq += 1
        data = dict(version=VERSION, session=self.session, seq=self.seq,
                    cycle=self.cycle, cycle_key=self.key, t=time.monotonic()-self.started,
                    kind=kind, stage=self.stage, pose=self.display,
                    pose_source=self.source, command=self.command, prad=self.prad,
                    target=self.target, target_source=self.target_source, task_plan=self.plan,
                    status=self.status, error=self.error)
        try:
            self.send(json.dumps(data, ensure_ascii=True, allow_nan=False).encode('ascii'))
        except (OSError, ValueError):
            pass  # no UI / full UDP buffer must not affect motion

    def observe(self, path, log):
        key = str(path)
        if key != self.key:
            self.reset_cycle(log.get('cycle'), key)
        self.target = finite_xy(log.get('target_xy_mm'))
        locked = self.target_source == 'LOCKED' or (log.get('initial_prad') is not None and log.get('status') != 'STOPPED_OR_FAILED')
        self.target_source = ('LOCKED' if locked else 'TRIGGER') if self.target is not None else None
        plan = log.get('plan')
        if plan is not self.plan_ref:
            try:
                self.plan = plan_summary(log)
            except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
                self.plan = None  # malformed summary must not suppress motion telemetry
            self.plan_ref = plan
        self.status = log.get('status', 'WAITING')
        self.error = str(log.get('stop_reason', ''))[:500]
        meta = (self.status, tuple(self.target or ()), self.target_source, id(self.plan_ref), self.error)
        emitted = False
        # A sent command is valid only after the existing motion call returns successfully.
        count = int(log.get('sent_batches', 0))
        if count > self.sent_count:
            self.sent_count = count
            if (log.get('last_attempted_stage') == log.get('last_completed_stage')
                    and log.get('last_attempted_step') == log.get('last_completed_step')):
                partial = log.get('last_attempted_pose_us', {})
                if self.display is not None:
                    cmd = list(self.command or self.display)
                    display = list(self.display)
                    for k, n in partial.items():
                        i = int(k)
                        if 0 <= i < 6:
                            cmd[i] = display[i] = int(n)
                    self.command, self.display = cmd, display
                    self.source = 'COMMAND'
                    self.stage = log['last_completed_stage']
                    self.emit('command')
                    emitted = True
        # Stage feedback: do not send new queries. Use only existing PRAD records.
        candidates = [('initial', 'HOME', log.get('initial_prad'))]
        candidates += [(f'stage:{stage}', stage, data.get('PRAD'))
                       for stage, data in log.get('stage_readback', {}).items()]
        # The extra high-approach feedback is before the first descent.
        # Only act on a NEW record; don't replay it after later stages.
        candidates += [('high-extra','HIGH_APPROACH', log.get('after_high_approach_prad')),
                       ('final','RETURN_HOME',log.get('final_prad'))]
        for name, stage, mapping in candidates:
            if name in self.readbacks:
                continue
            values = vector(mapping)
            if values is None:
                continue
            self.readbacks.add(name)
            self.prad = list(values)
            self.display = list(values)
            self.source = 'PRAD'
            self.stage = stage
            self.emit('readback')
            emitted = True
        if not emitted and meta != self.last_meta:
            self.emit('state')
        self.last_meta = meta

    def finish(self):
        self.status = 'SESSION_ENDED'
        self.emit('state')
        if self.sock is not None:
            self.sock.close()


def receiver():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(ADDRESS)
        sock.setblocking(False)
    except BaseException:
        sock.close()
        raise
    return sock
