#!/usr/bin/env python3
"""640x480 비전 차선 주행 + 파란색 종료 감지 + 두 기둥 주차.

차선 인식: 노란 픽셀을 바닥 좌표로 옮긴 뒤, 왼쪽/오른쪽 선을 함께 만족하는
중심 경로(원호) 하나를 맞춘다. 거리 단위 W는 차선 폭(노란 선 사이 거리)이다.

실행:
  python3 vision_parking_drive.py                    실제 주행
  python3 vision_parking_drive.py --record run.avi   주행하면서 카메라 영상 저장
  python3 vision_parking_drive.py --replay run.avi   모터 없이 확인 (run_result.avi 생성)
"""

import argparse
import os
import time

import cv2
import numpy as np


# ---------------------------------------------------------------- 카메라
CAMERA_INDEX = 0
FRAME_WIDTH, FRAME_HEIGHT = 640, 480
FLIP_HORIZONTAL = False         # 창의 화면이 실제와 좌우 반대로 보일 때만 True
ROI_TOP, ROI_BOTTOM = 100, FRAME_HEIGHT
ROI_LEFT, ROI_RIGHT = 0, FRAME_WIDTH    # 좌우는 화면 전체 사용 (최대 범위)

# 직선 구간 영상에서 구한 카메라 보정값. 카메라 높이/각도를 바꾸면 다시 구해야 한다.
FOCAL_PX = 700.0
CAMERA_PITCH_DEG = 42.5         # 수평에서 아래로 숙인 각도
LANE_WIDTH_PER_HEIGHT = 0.673   # 차선 폭 / 카메라 높이

# ---------------------------------------------------------------- 노란색
YELLOW_HUE = (18, 38)
YELLOW_NORMAL_SV = (80, 90)     # 보통 밝기의 선: 채도, 명도 하한
YELLOW_BRIGHT_SV = (45, 150)    # 빛에 하얗게 뜬 선: 채도, 명도 하한
MAX_LINE_THICKNESS_W = 0.18     # 차선 폭 대비 이보다 두꺼운 노란 덩어리(나무 등)는 제거.
                                # 마스크 창에서 진짜 선이 빨강(제거)으로 보이면 올린다

# ---------------------------------------------------------------- 경로 추적 (단위 W)
FIT_GATE = 0.16                 # 예상 선 위치에서 이만큼 안에 있는 점만 사용
MIN_FIT_POINTS = 12             # 처음 찾을 때 필요한 점 수
MIN_TRACK_POINTS = 5            # 추적 중에는 구석에 남은 짧은 선도 사용
FULL_FIT_SPAN = 0.80            # 보이는 선이 이보다 짧으면 방향/곡률은 직전 값을 믿는다
LANE_WIDTH_LIMITS = (0.80, 1.20)  # 주행 중 학습하는 차선 폭의 허용 범위
LANE_WIDTH_LEARN = 0.10         # 양쪽 선이 보일 때 폭 갱신 비중
MAX_CURVATURE = 1.6             # 1/W. 1.0이면 회전 반경이 차선 폭과 같음
MAX_OFFSET_STEP = 0.30          # 한 프레임에 허용하는 중심 이동
MAX_HEADING_STEP = 0.45         # rad
PATH_SMOOTHING = 0.6            # 새 측정값 비중
LOST_HOLD_SECONDS = 0.2         # 놓쳐도 이 시간은 직전 경로로 주행. 고속에서 늘리면 이탈한다
RECHECK_FRAMES = 15             # 유실 후 이 프레임 동안 좌우를 바꿔 잡았는지 검사
LOST_RESET_SECONDS = 1.5        # 이 시간이 지나면 처음부터 다시 탐색

# ---------------------------------------------------------------- 주행
STRAIGHT_SPEED = 35
MIN_SPEED = 28                  # 커브에서도 이 출력 밑으로는 줄이지 않는다
LOOKAHEAD = 0.45                # 화면 하단에서 앞쪽 목표점까지 거리 (W). 빠를수록 멀어야 안정적이다
AXLE_BEHIND = 0.60              # 화면 하단에서 뒤쪽 바퀴축까지 거리 (W)
STEER_GAIN = 0.50               # 커브 바깥으로 밀리면 올리고, 좌우로 흔들리면 내린다
MAX_TURN_RATIO = 0.65
MAX_TURN_RATE = 90.0            # 초당 조향 변화 한도
CURVE_SLOW_GAIN = 14.0
LEFT_TRIM = 0.0
RIGHT_TRIM = 0.0

# ---------------------------------------------------------------- 파란색 종료
BLUE_LOWER = np.array([90, 80, 60], dtype=np.uint8)
BLUE_UPPER = np.array([135, 255, 255], dtype=np.uint8)
BLUE_ROI = (80, 220, 560, 475)
BLUE_MIN_AREA = 3500
BLUE_CONFIRM_FRAMES = 3

# ---------------------------------------------------------------- 기둥/주차
DISTANCE_PORT = "B"
PILLAR_NEAR_CM = 15
PILLAR_CLEAR_READS = 3
LEFT_MOTOR_PORT, RIGHT_MOTOR_PORT = "E", "F"
PARK_TURN_POWER = 25
PARK_TURN_SECONDS = 0.60
PARK_REVERSE_POWER = -25
PARK_REVERSE_SECONDS = 1.40
PARK_COUNTERTURN_SECONDS = 0.60
PARK_SETTLE_SECONDS = 0.50

SHOW_WINDOWS = True
LOG_INTERVAL_SECONDS = 0.5


def clamp(value, low, high):
    return max(low, min(high, value))


class LaneTracker:
    """중심 경로 (offset, heading, curvature)를 추적한다. 모두 오른쪽이 +."""

    def __init__(self):
        pitch = np.radians(CAMERA_PITCH_DEG)
        self.sin, self.cos = np.sin(pitch), np.cos(pitch)
        self.y_bottom = 0.0
        self.y_bottom = self.to_ground(FRAME_WIDTH / 2, FRAME_HEIGHT - 1)[1]
        xs, ys = np.meshgrid(np.arange(ROI_LEFT, ROI_RIGHT), np.arange(ROI_TOP, ROI_BOTTOM))
        gx, gy = self.to_ground(xs, ys)
        self.ground_x, self.ground_y = gx.astype(np.float32), gy.astype(np.float32)
        # 행마다 차선 폭 1W가 몇 픽셀인지 -> 허용 선 두께의 절반 (열 벡터, 행 단위)
        b = (np.arange(ROI_TOP, ROI_BOTTOM) - FRAME_HEIGHT / 2) / FOCAL_PX
        px_per_w = FOCAL_PX * (self.sin + b * self.cos) * LANE_WIDTH_PER_HEIGHT
        self.half_thickness = (MAX_LINE_THICKNESS_W * px_per_w / 2).astype(np.float32)[:, None]
        self.path = np.zeros(3)
        self.lane_width = 1.0       # 한쪽 선만 보일 때 반대쪽 선을 복원하는 폭
        self.tracking = False
        self.sides = "--"
        self.width = None
        self.recheck = 0

    def reset(self):
        """넓은 재탐색으로 바꾼다. 차는 멈춰 있으므로 마지막 경로는 기억해 둔다."""
        self.tracking = False

    # ----- 좌표 변환
    def to_ground(self, x, y):
        a = (np.asarray(x, dtype=float) - FRAME_WIDTH / 2) / FOCAL_PX
        b = (np.asarray(y, dtype=float) - FRAME_HEIGHT / 2) / FOCAL_PX
        d = self.sin + b * self.cos
        return (a / d / LANE_WIDTH_PER_HEIGHT,
                (self.cos - b * self.sin) / d / LANE_WIDTH_PER_HEIGHT - self.y_bottom)

    def to_image(self, x, y):
        x = np.asarray(x) * LANE_WIDTH_PER_HEIGHT
        y = (np.asarray(y) + self.y_bottom) * LANE_WIDTH_PER_HEIGHT
        depth = y * self.cos + self.sin
        return (FRAME_WIDTH / 2 + FOCAL_PX * x / depth,
                FRAME_HEIGHT / 2 + FOCAL_PX * (self.cos - y * self.sin) / depth)

    # ----- 노란 선
    def yellow_mask(self, frame):
        hsv = cv2.cvtColor(frame[ROI_TOP:ROI_BOTTOM, ROI_LEFT:ROI_RIGHT], cv2.COLOR_BGR2HSV)
        low, high = YELLOW_HUE
        mask = cv2.bitwise_or(
            cv2.inRange(hsv, (low, *YELLOW_NORMAL_SV), (high, 255, 255)),
            cv2.inRange(hsv, (low, *YELLOW_BRIGHT_SV), (high, 255, 255)))
        # OPEN은 커브의 얇은 선까지 지우므로 쓰지 않는다. 끊긴 곳만 메운다.
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        self.raw_mask = mask.copy()     # 디버그: 필터 전 HSV 마스크
        # 선 두께(테두리까지 거리 x2)가 그 높이의 허용 두께보다 큰 부분만 덩어리로 본다.
        # 가까운 쪽(화면 아래)은 선이 두껍게 보이므로 허용 두께도 행마다 커진다.
        inside = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        core = np.where(inside > self.half_thickness, 0, 255).astype(np.uint8)
        if (core == 0).any():
            # 덩어리 중심에서 반 두께 안쪽(= 덩어리 자신)만 지운다. 붙어 있는 차선은 남는다.
            to_core = cv2.distanceTransform(core, cv2.DIST_L2, 3)
            mask[to_core <= self.half_thickness + 2] = 0
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        x, y, w, h = stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3]
        # 화면 가장자리에 걸친 조각은 잘린 차선일 수 있으므로 짧아도 남긴다.
        at_edge = (x == 0) | (x + w == mask.shape[1]) | (y + h == mask.shape[0])
        keep = np.where(np.maximum(w, h) >= np.where(at_edge, 8, 25), 255, 0).astype(np.uint8)
        keep[0] = 0
        return keep[labels]

    def ground_points(self, mask):
        """가까운 선의 픽셀이 결과를 지배하지 않도록 바닥 격자당 점 하나로 줄인다."""
        index = np.flatnonzero(mask)
        if index.size == 0:
            return np.empty((0, 2))
        x, y = self.ground_x.ravel()[index], self.ground_y.ravel()[index]
        cell = (np.floor(x / 0.05).astype(np.int64) + 1000) * 10000 + np.floor(y / 0.05).astype(np.int64)
        _, inverse, counts = np.unique(cell, return_inverse=True, return_counts=True)
        return np.column_stack((np.bincount(inverse, x) / counts, np.bincount(inverse, y) / counts))

    # ----- 경로 맞추기
    @staticmethod
    def lateral(points, path):
        """중심 경로에서 각 점까지의 좌우 거리. 경로 뒤쪽 원호는 제외 표시한다."""
        offset, heading, curve = path
        dx, dy = points[:, 0] - offset, points[:, 1]
        c, s = np.cos(heading), np.sin(heading)
        side, ahead = c * dx - s * dy, s * dx + c * dy
        a = curve * (side ** 2 + ahead ** 2) - 2 * side
        distance = -a / (1 + np.sqrt(np.maximum(0.0, 1 + curve * a)))
        # 원 중심을 지나 90도 넘게 돌아간 부분은 같은 차로로 보지 않는다.
        valid = (ahead > -0.4) & (1 - curve * side > 0.0)
        return distance, valid

    def residual(self, points, path):
        distance, valid = self.lateral(points, path)
        half = self.lane_width / 2
        return np.where(distance >= 0, distance - half, distance + half), distance, valid

    def refine(self, points, start, prior):
        path = np.array(start, dtype=float)
        minimum = MIN_TRACK_POINTS if self.tracking else MIN_FIT_POINTS
        step = 1e-4
        for iteration in range(10):
            gate = FIT_GATE * (1.6 if iteration < 4 else 1.0)
            error, distance, valid = self.residual(points, path)
            weight = np.where(valid & (np.abs(error) < gate), (1 - (error / gate) ** 2) ** 2, 0.0)
            used = points[weight > 0]
            if len(used) < minimum:
                return None
            # 짧은 선 조각으로는 방향과 곡률을 알 수 없다. 위치만 보정하게 한다.
            short = clamp(1.0 - np.ptp(used, axis=0).max() / FULL_FIT_SPAN, 0.0, 1.0)
            prior_weight = np.array([1.5, 1.5 + 60 * short, 0.4 + 60 * short])
            jacobian = np.empty((len(points), 3))
            for k in range(3):
                moved = path.copy()
                moved[k] += step
                jacobian[:, k] = (self.lateral(points, moved)[0] - distance) / step
            weighted = jacobian * weight[:, None]
            matrix = weighted.T @ jacobian + np.diag(prior_weight)
            vector = weighted.T @ error + prior_weight * (path - prior)
            delta = np.clip(np.linalg.solve(matrix, -vector), -0.3, 0.3)
            path += delta
            path[2] = clamp(path[2], -MAX_CURVATURE, MAX_CURVATURE)
            if np.abs(delta).max() < 1e-3:
                break
        error, distance, valid = self.residual(points, path)
        inlier = valid & (np.abs(error) < FIT_GATE)
        support = float(np.sum((1 - (error[inlier] / FIT_GATE) ** 2)))
        return path, support, inlier, distance

    def update(self, frame):
        """성공하면 True. 실패하면 직전 경로를 그대로 둔다."""
        found = self.track(frame)
        if not found:
            self.recheck = RECHECK_FRAMES
        elif self.recheck > 0:
            self.recheck -= 1
        if self.recheck > 0 and self.tracking and self.sides != "LR":
            found = self.fix_swapped_side() or found
        return found

    def fix_swapped_side(self):
        """안 보이는 동안 차가 움직여 왼쪽/오른쪽 선을 바꿔 잡았으면 바로잡는다.

        차선 폭만큼 옆으로 옮긴 경로가 양쪽 선을 모두 설명할 때만 바꾼다.
        """
        if len(self.points) < MIN_FIT_POINTS:
            return False
        best = None
        for shift in (-self.lane_width, self.lane_width):
            start = self.path + np.array([shift, 0.0, 0.0])
            for curve in (0.0, -0.6, 0.6):
                result = self.refine(self.points, start + np.array([0.0, 0.0, curve]), start)
                if result is None:
                    continue
                path, support, inlier, distance = result
                spans = [np.ptp(self.points[side], axis=0).max() if side.sum() >= 6 else 0.0
                         for side in (inlier & (distance < 0), inlier & (distance > 0))]
                if min(spans) > 0.35 and abs(path[0]) < 0.8 and (best is None or support > best[0]):
                    best = (support, path)
        if best is None:
            return False
        self.path, self.sides, self.recheck = best[1], "LR", 0
        return True

    def track(self, frame):
        mask = self.yellow_mask(frame)
        points = self.ground_points(mask)
        self.mask, self.points, self.sides, self.width = mask, points, "--", None
        if len(points) < (MIN_TRACK_POINTS if self.tracking else MIN_FIT_POINTS):
            return False

        starts = [self.path]
        curves = (-0.6, 0.6) if self.tracking else (-1.2, -0.6, 0.6, 1.2)
        starts += [self.path + np.array([0.0, 0.0, c]) for c in curves]
        if not self.tracking:
            starts.append(np.zeros(3))
            starts += [self.path + np.array([0.0, h, 0.0]) for h in (-0.4, 0.4)]

        best = None
        for start in starts:
            result = self.refine(points, start, self.path)
            if result is None:
                continue
            path, support, inlier, distance = result
            change = path - self.path
            if self.tracking and (abs(change[0]) > MAX_OFFSET_STEP
                                  or abs(change[1]) > MAX_HEADING_STEP):
                continue                       # 옆 차로나 잡음으로 튄 결과
            if abs(path[0]) > 0.8 or abs(path[1]) > 1.2:
                continue
            score = support - 15 * abs(change[0]) - 6 * abs(change[1]) - 3 * abs(change[2])
            if best is None or score > best[0]:
                best = (score, path, inlier, distance)
            # 직전 경로에서 바로 잘 맞으면 다른 시작점은 계산하지 않는다.
            if self.tracking and support > 0.7 * len(points):
                break
        if best is None:
            return False
        _, path, inlier, distance = best
        used = points[inlier]
        minimum, span = (MIN_TRACK_POINTS, 0.15) if self.tracking else (MIN_FIT_POINTS, 0.35)
        if len(used) < minimum or np.ptp(used, axis=0).max() < span:
            return False

        left, right = inlier & (distance < 0), inlier & (distance > 0)
        has_left, has_right = left.sum() >= 6, right.sum() >= 6
        self.sides = ("L" if has_left else "-") + ("R" if has_right else "-")
        if has_left and has_right:
            self.width = float(np.median(distance[right]) - np.median(distance[left]))
            # 커브는 안팎 선의 원 중심이 달라 폭이 부정확하므로 직선에서만 배운다.
            if abs(path[2]) < 0.3 and min(np.ptp(points[left], axis=0).max(),
                                          np.ptp(points[right], axis=0).max()) > 0.6:
                measured = clamp(self.width, *LANE_WIDTH_LIMITS)
                self.lane_width += LANE_WIDTH_LEARN * (measured - self.lane_width)
        ratio = PATH_SMOOTHING if self.tracking else 1.0
        self.path = self.path + ratio * (path - self.path)
        self.tracking = True
        return True

    # ----- 결과 사용
    def along(self, distance, side=0.0):
        """경로를 따라 distance만큼 간 뒤 오른쪽으로 side만큼 떨어진 바닥 좌표."""
        offset, heading, curve = self.path
        t = np.asarray(distance, dtype=float)
        half = curve * t / 2
        chord = t * np.sinc(half / np.pi)
        angle = heading + curve * t
        return (offset + chord * np.sin(heading + half) + side * np.cos(angle),
                chord * np.cos(heading + half) - side * np.sin(angle))

    def steering_curvature(self):
        """목표점을 지나는 원호의 곡률 (pure pursuit). 오른쪽이 +."""
        x, y = self.along(LOOKAHEAD)
        y = y + AXLE_BEHIND
        return float(2 * x / (x * x + y * y))

    def draw(self, frame):
        view = frame.copy()
        view[ROI_TOP:ROI_BOTTOM, ROI_LEFT:ROI_RIGHT][self.mask > 0] = (255, 0, 255)
        t = np.linspace(0, 1.8, 40)
        half = self.lane_width / 2
        # 초록: 실제로 보이는 선, 주황: 차선 폭으로 복원한 선, 빨강: 주행 중심
        seen, guessed = (0, 255, 0), (0, 165, 255)
        for side, color in ((-half, seen if "L" in self.sides else guessed), (0.0, (0, 0, 255)),
                            (half, seen if "R" in self.sides else guessed)):
            u, v = self.to_image(*self.along(t, side))
            line = np.clip(np.column_stack((u, v)), -5000, 5000).astype(np.int32)
            cv2.polylines(view, [line], False, color, 2)
        return view

    def draw_mask(self):
        """HSV 마스크: 흰색=차선 후보로 사용, 빨강=두께/크기 필터가 지운 노란 픽셀."""
        view = np.zeros((*self.raw_mask.shape, 3), np.uint8)
        view[self.raw_mask > 0] = (0, 0, 255)
        view[self.mask > 0] = (255, 255, 255)
        cv2.putText(view, "white=used  red=removed by filter", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        return view


class VisionParkingDrive:
    def __init__(self, replay=None, record=None):
        self.replay = replay
        self.motors = self.distance = self.writer = None
        if replay is None:
            from HandsON_BuildHat_API import DistanceSensor, MotorPair
            self.motors = MotorPair(LEFT_MOTOR_PORT, RIGHT_MOTOR_PORT)
            self.distance = DistanceSensor(DISTANCE_PORT)
        self.cap = cv2.VideoCapture(CAMERA_INDEX if replay is None else replay)
        if not self.cap.isOpened():
            raise RuntimeError("카메라(또는 영상 파일)를 열 수 없습니다.")
        if replay is None:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.result = None
        if replay is not None:
            path = os.path.splitext(replay)[0] + "_result.avi"
            self.result = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"),
                                          15, (FRAME_WIDTH, FRAME_HEIGHT))
            if not self.result.isOpened():
                raise RuntimeError(f"결과 영상을 만들 수 없습니다: {path}")
            print(f"결과 영상: {path}")
        if record:
            self.writer = cv2.VideoWriter(record, cv2.VideoWriter_fourcc(*"MJPG"),
                                          15, (FRAME_WIDTH, FRAME_HEIGHT))
            if not self.writer.isOpened():
                raise RuntimeError(f"녹화 파일을 만들 수 없습니다: {record}")

        self.tracker = LaneTracker()
        self.last_seen = None
        self.previous_time = None
        self.turn_command = 0.0
        self.speed_command = float(MIN_SPEED)
        self.pillar_state = "WAIT_FIRST"
        self.clear_reads = 0
        self.blue_hits = 0
        self.last_log = 0.0
        self.done = False

    def stop_motors(self):
        if self.motors is not None:
            self.motors.stop()

    def read_frame(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
        # --record 영상은 반전된 뒤 저장되므로 재생할 때 다시 뒤집지 않는다.
        if FLIP_HORIZONTAL and self.replay is None:
            frame = cv2.flip(frame, 1)
        if self.writer is not None:
            self.writer.write(frame)
        return frame

    def detect_blue_finish(self, frame):
        x1, y1, x2, y2 = BLUE_ROI
        hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, BLUE_LOWER, BLUE_UPPER)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        largest = max((int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, count)), default=0)
        self.blue_hits = self.blue_hits + 1 if largest >= BLUE_MIN_AREA else 0
        return self.blue_hits >= BLUE_CONFIRM_FRAMES, largest

    def update_pillar_sequence(self):
        if self.distance is None:
            return False
        cm = self.distance.get_distance_cm()
        near = cm is not None and 0 < cm < PILLAR_NEAR_CM
        if self.pillar_state == "WAIT_FIRST" and near:
            self.pillar_state = "PASS_FIRST"
            self.clear_reads = 0
            print(f"첫 번째 기둥 감지 ({cm:.1f} cm), 통과 확인 중")
        elif self.pillar_state == "PASS_FIRST":
            self.clear_reads = 0 if near else self.clear_reads + 1
            if self.clear_reads >= PILLAR_CLEAR_READS:
                self.pillar_state = "WAIT_SECOND"
                print("첫 기둥이 시야에서 벗어남. 두 번째 기둥 대기")
        elif self.pillar_state == "WAIT_SECOND" and near:
            print(f"두 번째 기둥 감지 ({cm:.1f} cm): 주차 동작 시작")
            return True
        return False

    def drive_lane(self, frame, now):
        """차선을 추적해 모터를 구동하고 (왼쪽, 오른쪽) 명령을 돌려준다."""
        dt = 0.07 if self.previous_time is None else clamp(now - self.previous_time, 0.01, 0.20)
        self.previous_time = now
        found = self.tracker.update(frame)
        if found:
            self.last_seen = now
        lost_for = 0.0 if found else (float("inf") if self.last_seen is None else now - self.last_seen)

        if lost_for > LOST_HOLD_SECONDS:
            self.stop_motors()
            self.speed_command, self.turn_command = float(MIN_SPEED), 0.0
            if lost_for > LOST_RESET_SECONDS and self.tracker.tracking:
                self.tracker.reset()
            if now - self.last_log >= LOG_INTERVAL_SECONDS:
                print("차선을 못 찾음: 안전 정지")
                self.last_log = now
            return 0, 0

        curvature = self.tracker.steering_curvature()
        bend = max(abs(curvature), abs(self.tracker.path[2]))
        desired = MIN_SPEED if not found else clamp(
            STRAIGHT_SPEED - CURVE_SLOW_GAIN * bend, MIN_SPEED, STRAIGHT_SPEED)
        self.speed_command += clamp(desired - self.speed_command, -4.0, 1.5)
        limit = self.speed_command * MAX_TURN_RATIO
        target = clamp(self.speed_command * STEER_GAIN * curvature, -limit, limit)
        change = MAX_TURN_RATE * dt
        self.turn_command = clamp(
            self.turn_command + clamp(target - self.turn_command, -change, change), -limit, limit)
        left = int(round(clamp(self.speed_command + self.turn_command + LEFT_TRIM, 0, 100)))
        right = int(round(clamp(self.speed_command - self.turn_command + RIGHT_TRIM, 0, 100)))
        if self.motors is not None:
            self.motors.start_tank(left, right)

        if now - self.last_log >= LOG_INTERVAL_SECONDS:
            offset, heading, curve = self.tracker.path
            width = "" if self.tracker.width is None else f", 폭={self.tracker.width:.2f}W"
            print(f"차선[{self.tracker.sides}] 중심={offset:+.2f}W, 방향={np.degrees(heading):+.0f}도, "
                  f"곡률={curve:+.2f}{width}, 조향={self.turn_command:+.1f}, L/R={left}/{right}"
                  + ("" if found else " (직전 경로 유지)"))
            self.last_log = now
        return left, right

    def parking_maneuver(self):
        self.motors.stop()
        time.sleep(PARK_SETTLE_SECONDS)
        # 시간 기반 동작이므로 실제 차량과 주차 칸에서 저속으로 조정해야 한다.
        self.motors.start_tank(-PARK_TURN_POWER, PARK_TURN_POWER)
        time.sleep(PARK_TURN_SECONDS)
        self.motors.stop()
        time.sleep(0.2)
        self.motors.start_tank(PARK_REVERSE_POWER, PARK_REVERSE_POWER)
        time.sleep(PARK_REVERSE_SECONDS)
        self.motors.stop()
        time.sleep(0.2)
        self.motors.start_tank(PARK_TURN_POWER, -PARK_TURN_POWER)
        time.sleep(PARK_COUNTERTURN_SECONDS)
        self.motors.stop()
        print("주차 동작 종료 (위치 확인 필요)")

    def run(self):
        print("비전 주행 시작. 파란 영역이면 종료, 두 번째 기둥이면 주차합니다. Ctrl+C 종료")
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 15.0
        frame_index = 0
        while not self.done:
            frame = self.read_frame()
            if frame is None:
                if self.replay is not None:
                    break
                self.stop_motors()
                print("카메라 프레임 수신 실패: 정지")
                time.sleep(0.1)
                continue
            frame_index += 1
            now = time.monotonic() if self.replay is None else frame_index / fps

            blue, blue_area = self.detect_blue_finish(frame)
            if blue:
                self.stop_motors()
                print(f"파란색 종료 영역 확인 (area={blue_area}px): 주행 종료")
                break
            if self.update_pillar_sequence():
                self.parking_maneuver()
                break

            left, right = self.drive_lane(frame, now)
            if SHOW_WINDOWS or self.replay is not None:
                view = self.debug_view(frame, left, right, blue_area)
                if self.result is not None:
                    self.result.write(view)
                else:
                    cv2.imshow("Vision lane drive", view)
                    cv2.imshow("Yellow mask", self.tracker.draw_mask())
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

    def debug_view(self, frame, left, right, blue_area):
        view = self.tracker.draw(frame)
        cv2.rectangle(view, (ROI_LEFT, ROI_TOP), (ROI_RIGHT - 1, ROI_BOTTOM - 1), (0, 255, 0), 1)
        x1, y1, x2, y2 = BLUE_ROI
        cv2.rectangle(view, (x1, y1), (x2, y2), (255, 0, 0), 1)
        offset, heading, curve = self.tracker.path
        lines = (f"lane[{self.tracker.sides}] L/R={left}/{right}",
                 f"offset={offset:+.2f}W head={np.degrees(heading):+.0f}deg curve={curve:+.2f}",
                 f"turn={self.turn_command:+.1f} blue={blue_area}px pillar={self.pillar_state}")
        for i, text in enumerate(lines):
            cv2.putText(view, text, (10, 28 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        # 노란 화살표: 코드가 의도한 조향 방향 (오른쪽 = 오른쪽으로 돌려는 중)
        cx, cy = FRAME_WIDTH // 2, FRAME_HEIGHT - 20
        tip = int(clamp(cx + 6 * self.turn_command, 20, FRAME_WIDTH - 20))
        cv2.arrowedLine(view, (cx, cy), (tip, cy), (0, 255, 255), 4, tipLength=0.3)
        return view

    def close(self):
        try:
            self.stop_motors()
        finally:
            self.cap.release()
            if self.writer is not None:
                self.writer.release()
            if self.result is not None:
                self.result.release()
            elif SHOW_WINDOWS:
                cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replay", help="모터 없이 확인할 영상 파일")
    parser.add_argument("--record", help="카메라 영상을 저장할 .avi 파일")
    args = parser.parse_args()
    car = None
    try:
        car = VisionParkingDrive(replay=args.replay, record=args.record)
        car.run()
    except KeyboardInterrupt:
        print("사용자 중단")
    finally:
        if car is not None:
            car.close()


if __name__ == "__main__":
    main()