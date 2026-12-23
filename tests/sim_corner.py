#!/usr/bin/env python3
"""폐루프 커브 주행 시뮬레이션 (실제 모터/카메라/센서 사용 안 함).

합성 트랙(직선 -> 90도 커브 -> 직선)을 코드의 카메라 모델로 그려
VisionParkingDrive.drive_lane()에 넣고, 나온 모터 명령으로 가상의 차를 움직인다.
좌회전은 우회전 장면의 거울상(화면 좌우 반전 + 좌우 모터 교환)으로 정확히 만든다.

  python3 tests/sim_corner.py                          전체 조건
  python3 tests/sim_corner.py --quick                  일부 조건만 (빠름)
  python3 tests/sim_corner.py --set LOOKAHEAD=0.8      상수를 바꿔 비교 (여러 번 가능)
  python3 tests/sim_corner.py --video out.avi --only "corner R rin=0.1"   한 조건을 영상으로

--set CAMERA_AHEAD=1.2 처럼 샷시가 가려 안 보이는 구간도 바꿀 수 있다.
가정값(실차와 다를 수 있음): 바퀴 간격, 출력->속도 비율, 모터 지연, 15fps, 완벽한 카메라 보정.
"""
import argparse
import importlib.util
import itertools
import os
from multiprocessing import Pool

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "06_challenge", "vision_parking_drive.py")

FPS = 15.0
TRACK_W = 0.55          # 바퀴 간격 (W)
MOTOR_TAU = 0.08        # 모터 반응 시간상수 (s)
TAPE = 0.08             # 노란 테이프 폭 (W)
START_BACK = 3.0        # 커브 모서리 앞 출발 거리 (W)
EXIT_GOAL = 2.5         # 커브 뒤 이만큼 가면 완주 (W)
TIME_LIMIT = 15.0
STOP_LIMIT = 2.0        # 이 시간 이상 멈춰 있으면 실패
CAMERA_AHEAD = 0.6      # 뒷바퀴축에서 ROI 하단이 닿는 바닥까지 거리 (W). 샷시가 가리면 커진다
REVERSE_PX = 20         # 커브 구간에서 반대쪽 조향 오차가 이 픽셀보다 크면 역조향


def load(overrides, src=SRC):
    spec = importlib.util.spec_from_file_location("vpd", src)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for key, value in overrides.items():
        if not hasattr(m, key):
            raise SystemExit(f"없는 상수: {key}")
        setattr(m, key, value)
    m.SHOW_WINDOWS = False
    m.LOG_INTERVAL_SECONDS = 1e9
    return m


# ---------------------------------------------------------------- 트랙 (우회전 기준)
def _seg(p, q, step=0.02):
    p, q = np.asarray(p, float), np.asarray(q, float)
    n = max(2, int(np.hypot(*(q - p)) / step) + 1)
    return p + (q - p) * np.linspace(0, 1, n)[:, None]


def _arc(c, r, a0, a1, step=0.02):
    n = max(2, int(abs(a1 - a0) * r / step) + 1)
    a = np.linspace(a0, a1, n)
    return np.column_stack((c[0] + r * np.cos(a), c[1] + r * np.sin(a)))


def build_track(kind, r_in, r_out):
    """북쪽(+y)으로 달리다 동쪽(+x)으로 도는 트랙. 안쪽 선=오른쪽, 바깥 선=왼쪽.

    입구 차로 x in [-1, 0], 출구 차로 y in [0, 1]. 반환: (안쪽 선, 바깥 선) 점열.
    """
    far = START_BACK + 2.0
    if kind == "straight":
        return _seg((0, -far), (0, far)), _seg((-1, -far), (-1, far))
    inner = np.vstack((_seg((0, -far), (0, -r_in)),
                       _arc((r_in, -r_in), r_in, np.pi, np.pi / 2),
                       _seg((r_in, 0), (far, 0))))
    c = (-1 + r_out, 1 - r_out)
    outer = np.vstack((_seg((-1, -far), (-1, c[1])),
                       _arc(c, r_out, np.pi, np.pi / 2),
                       _seg((c[0], 1), (far, 1))))
    return inner, outer


def dedupe(line):
    """이어 붙인 곳의 중복 점 제거 (방향 벡터가 0이 되지 않게)."""
    keep = np.ones(len(line), bool)
    keep[1:] = np.linalg.norm(np.diff(line, axis=0), axis=1) > 1e-9
    return line[keep]


def signed_distance(line, p, inside_left):
    """선까지 거리. 차로 쪽이면 +, 선을 넘어가면 -."""
    d = line - p
    i = int(np.argmin(np.einsum("ij,ij->i", d, d)))
    j = min(i + 1, len(line) - 1)
    t = line[j] - line[j - 1]                       # 중복 점은 dedupe()로 없앴으므로 0이 아님
    cross = t[0] * (p[1] - line[i][1]) - t[1] * (p[0] - line[i][0])
    dist = float(np.sqrt(d[i] @ d[i]))
    return dist if (cross > 0) == inside_left else -dist


# ---------------------------------------------------------------- 렌더링
def tape_quads(line):
    t = np.gradient(line, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    n = np.column_stack((t[:, 1], -t[:, 0])) * TAPE / 2
    return line - n, line + n


def render(m, tracker, edges, pose, camera_ahead=CAMERA_AHEAD):
    """pose = (X, Y, heading): 뒷바퀴축 위치와 방향(북=0, 시계방향 +)."""
    X, Y, th = pose
    s, c = np.sin(th), np.cos(th)
    img = np.full((m.FRAME_HEIGHT, m.FRAME_WIDTH, 3), 28, np.uint8)
    quads = []
    for a, b in edges:
        pts = []
        for e in (a, b):
            dx, dy = e[:, 0] - X, e[:, 1] - Y
            fwd = dx * s + dy * c - camera_ahead       # ROI 하단 바닥점 기준 앞쪽 거리
            side = dx * c - dy * s
            pts.append((side, fwd))
        (xa, ya), (xb, yb) = pts
        ok = (ya > -0.3) & (yb > -0.3) & (ya < 8) & (yb < 8)
        ok = ok[:-1] & ok[1:]
        if not ok.any():
            continue
        ua, va = tracker.to_image(xa, ya)
        ub, vb = tracker.to_image(xb, yb)
        q = np.stack((np.column_stack((ua[:-1], va[:-1])), np.column_stack((ua[1:], va[1:])),
                      np.column_stack((ub[1:], vb[1:])), np.column_stack((ub[:-1], vb[:-1]))), axis=1)
        q = q[ok]
        q = q[np.all(np.abs(q) < 4000, axis=(1, 2))]
        quads.extend(np.round(q).astype(np.int32))
    if quads:
        cv2.fillPoly(img, quads, (0, 215, 235))
    return img


class FakeMotors:
    def __init__(self):
        self.command = (0, 0)

    def start_tank(self, left, right):
        self.command = (left, right)

    def stop(self):
        self.command = (0, 0)


# ---------------------------------------------------------------- 한 번 주행
def run_case(case, overrides=None, video=None, src=SRC):
    overrides = dict(overrides or {})
    global CAMERA_AHEAD_RUN
    CAMERA_AHEAD_RUN = overrides.pop("CAMERA_AHEAD", CAMERA_AHEAD)
    m = load(overrides, src)
    kind, turn, r_in, r_out, offset, heading_deg, speed_k, delay = case
    inner, outer = (dedupe(line) for line in build_track(kind, r_in, r_out))
    edges = [tape_quads(inner), tape_quads(outer)]
    car = m.VisionParkingDrive.__new__(m.VisionParkingDrive)
    car.motors, car.distance, car.replay = FakeMotors(), None, None
    car.reset_state()
    mirror = turn == "L"
    # 우회전 좌표에서 상태를 계산한다. 좌회전은 화면만 거울로 보여주고 모터를 맞바꾼다.
    x0, y0 = -0.5 + (-offset if mirror else offset), -START_BACK
    pose = np.array([x0, y0, np.radians(-heading_deg if mirror else heading_deg)])
    wheel = np.zeros(2)
    queue = [(0, 0)] * delay
    dt = 1.0 / FPS
    max_dev, reverse, stopped_for, result = 0.0, 0, 0.0, "timeout"
    writer = None
    if video:
        writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), FPS,
                                 (m.FRAME_WIDTH, m.FRAME_HEIGHT))
    for k in range(int(TIME_LIMIT * FPS)):
        now = k * dt
        frame = render(m, car.tracker, edges, pose, CAMERA_AHEAD_RUN)
        if mirror:
            frame = cv2.flip(frame, 1)
        left, right = car.drive_lane(frame, now)
        steer = car.steer_error
        if mirror:
            left, right, steer = right, left, -steer
        if writer is not None:
            view = car.debug_view(frame, left, right, 0)
            writer.write(view)
        queue.append(car.motors.command if not mirror else car.motors.command[::-1])
        cmd = np.array(queue.pop(0), float)
        # 바퀴 속도: 1차 지연. 차동구동 기구학 (왼쪽이 빠르면 시계방향 = 오른쪽 회전)
        for _ in range(4):
            h = dt / 4
            wheel += (cmd * speed_k - wheel) * min(1.0, h / MOTOR_TAU)
            v, w = wheel.mean(), (wheel[0] - wheel[1]) / TRACK_W
            pose[2] += w * h
            pose[0] += v * np.sin(pose[2]) * h
            pose[1] += v * np.cos(pose[2]) * h
        p = pose[:2]
        d_in = signed_distance(inner, p, inside_left=True)
        d_out = signed_distance(outer, p, inside_left=False)
        dev = (d_out - d_in) / 2                    # +: 안쪽 선 쪽, -: 바깥 선 쪽
        max_dev = max(max_dev, abs(dev))
        in_corner = kind != "straight" and p[1] > -1.2 and p[0] < 0.8
        if in_corner and car.last_seen == now and steer < -REVERSE_PX:
            reverse += 1
        if d_in < 0 or d_out < 0:
            result = "off"
            break
        stopped_for = stopped_for + dt if wheel.mean() < 0.01 else 0.0
        if stopped_for > STOP_LIMIT:
            result = "stopped"
            break
        done = p[1] > 3.0 if kind == "straight" else p[0] > EXIT_GOAL
        if done:
            result = "ok"
            break
    if writer is not None:
        writer.release()
    return case, result, max_dev, reverse


def all_cases(quick=False):
    offsets, headings = ((-0.15, 0.0, 0.15), (-8, 0, 8)) if not quick else ((0.0, 0.15), (0, 8))
    speeds, delays = (0.022, 0.035), (1, 3)
    cases = []
    for turn, r_in, r_out, o, h, sk, d in itertools.product(
            "RL", (0.1, 0.25), (0.8, 1.25), offsets, headings, speeds, delays):
        cases.append(("corner", turn, r_in, r_out, o, h, sk, d))
    for turn, o, h, sk, d in itertools.product("RL", offsets, headings, speeds, delays):
        cases.append(("gentle", turn, 1.5, 2.5, o, h, sk, d))
    for o, h, sk, d in itertools.product(offsets, headings, speeds, delays):
        cases.append(("straight", "R", 0, 0, o, h, sk, d))
    return cases


def _worker(args):
    return run_case(*args)


def summarize(results):
    rows = {}
    for (kind, *_), result, dev, rev in results:
        rows.setdefault(kind, []).append((result, dev, rev))
    print(f"{'구간':8s} {'조건':>4s} {'완주':>9s} {'완주+이탈≤0.4':>12s} {'최대이탈 중앙값':>14s} "
          f"{'최대이탈 최대':>12s} {'역조향 런':>8s}  실패 내역")
    for kind in ("straight", "gentle", "corner"):
        if kind not in rows:
            continue
        r = rows[kind]
        ok = [x for x in r if x[0] == "ok"]
        devs = np.array([x[1] for x in r])
        fails = {}
        for x in r:
            if x[0] != "ok":
                fails[x[0]] = fails.get(x[0], 0) + 1
        good = sum(x[1] <= 0.4 for x in ok)
        print(f"{kind:8s} {len(r):4d} {len(ok):4d} ({len(ok) / len(r):4.0%}) "
              f"{good:5d} ({good / len(r):4.0%}) {np.median(devs):14.2f} "
              f"{devs.max():12.2f} {sum(x[2] > 0 for x in r):8d}  {fails or '-'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--video", help="--only 로 고른 첫 조건을 영상으로 저장")
    parser.add_argument("--only", default="", help='조건 이름에 이 글자가 들어간 것만 (예: "corner R")')
    parser.add_argument("--fails", action="store_true", help="실패한 조건 목록 출력")
    parser.add_argument("--src", default=SRC, help="시험할 코드 파일 (기본: 06_challenge/vision_parking_drive.py)")
    args = parser.parse_args()
    overrides = {}
    for item in args.set:
        key, value = item.split("=", 1)
        try:
            overrides[key] = float(value)
        except ValueError:
            overrides[key] = value

    def name(c):
        return f"{c[0]} {c[1]} rin={c[2]} rout={c[3]} off={c[4]} head={c[5]} k={c[6]} delay={c[7]}"

    cases = [c for c in all_cases(args.quick) if args.only in name(c)]
    if args.video:
        case, result, dev, rev = run_case(cases[0], overrides, args.video, args.src)
        print(f"{name(case)} -> {result}, 최대이탈 {dev:.2f}W, 역조향 {rev}프레임, 영상 {args.video}")
        return
    with Pool() as pool:
        results = pool.map(_worker, [(c, overrides, None, args.src) for c in cases], chunksize=2)
    print("코드:", os.path.relpath(args.src), " 변경:", overrides or "없음")
    summarize(results)
    if args.fails:
        for case, result, dev, rev in results:
            if result != "ok" or dev > 0.4 or rev:
                print(f"  {name(case)} -> {result} dev={dev:.2f} rev={rev}")


if __name__ == "__main__":
    main()
