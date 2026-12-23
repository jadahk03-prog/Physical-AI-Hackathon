#!/usr/bin/env python3
"""640x480 비전 차선 주행 + 파란색 종료 감지 + 두 기둥 주차.

차선 인식: 노란 픽셀을 바닥 좌표로 옮긴 뒤, 왼쪽/오른쪽 선을 함께 만족하는
중심 경로(원호) 하나를 맞춘다. 거리 단위 W는 차선 폭(노란 선 사이 거리)이다.

실행:
  python3 vision_parking_drive.py                    실제 주행
  python3 vision_parking_drive.py --record run.avi   주행하면서 카메라 영상 저장
  python3 vision_parking_drive.py --replay run.avi   모터 없이 확인 (run_result.avi 생성)
  python3 vision_parking_drive.py --calibrate        카메라 위치를 바꾼 뒤 보정값 계산
  python3 vision_parking_drive.py --tune-color       노란색/노출 값 맞추기 (화면 필요)
"""

import argparse
import csv
import os
import time

import cv2
import numpy as np


# ---------------------------------------------------------------- 카메라
CAMERA_INDEX = 0
FRAME_WIDTH, FRAME_HEIGHT = 640, 480
FLIP_HORIZONTAL = False         # 창의 화면이 실제와 좌우 반대로 보일 때만 True
ROI_TOP, ROI_BOTTOM = 100, FRAME_HEIGHT
# 차체가 화면 아래에 보이면 ROI_BOTTOM을 차체 바로 위 y로 올린다. 차선/파란색/보정 모두
# 그 위만 보고, VIEW_AHEAD 등 바닥 거리도 ROI_BOTTOM 행이 닿는 바닥에서 잰다.
ROI_LEFT, ROI_RIGHT = 0, FRAME_WIDTH    # 좌우는 화면 전체 사용 (최대 범위)

# 직선 구간 영상에서 구한 카메라 보정값. 카메라 높이/각도를 바꾸면 다시 구해야 한다:
#   python3 vision_parking_drive.py --calibrate   (직선 차로 가운데에 차를 똑바로 두고)
FOCAL_PX = 700.0                # 카메라 렌즈 값. 카메라를 바꾸지 않으면 그대로 둔다
CAMERA_PITCH_DEG = 42.5         # 수평에서 아래로 숙인 각도
LANE_WIDTH_PER_HEIGHT = 0.673   # 차선 폭 / 카메라 높이

# ---------------------------------------------------------------- 노란색
# 값 맞추기: python3 vision_parking_drive.py --tune-color  (트랙 위에서 슬라이더로)
YELLOW_HUE = (20, 38)
YELLOW_NORMAL_SV = (80, 90)     # 보통 밝기의 선: 채도, 명도 하한
# 빛에 하얗게 뜬 선: 채도가 낮아 HSV로는 흰 바닥과 구분이 안 된다. Lab의 b(노랑-파랑 축)로 잡는다.
# 흰색/회색 바닥은 b=128 근처, 하얗게 뜬 노란색은 그보다 크다. 바닥이 잡히면 올리고 선이 끊기면 내린다
YELLOW_LAB_B_MIN = 145
YELLOW_PALE_V_MIN = 150         # 하얗게 뜬 선으로 볼 최소 밝기 (어두운 나무/갈색 제외)
YELLOW_PALE_HUE = (20, 40)      # 하얗게 뜬 선의 색조 범위. 나무/피부(H 12~18)는 빼야 한다
CAMERA_EXPOSURE = None          # None=자동 노출. 선이 하얗게 뜨면 --tune-color에서 찾은 값을 넣는다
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
# 경로 = 원호 두 개 (가까운 구간 + 먼 구간). 직선->급커브, 급커브->직선을 표현하기 위함
PATH_SPLIT = 0.6                # 가까운 원호 길이 (W)
CURVE_PAIR_WEIGHT = 0.5         # 두 곡률을 비슷하게 두려는 힘. 크면 원호 하나처럼 동작
MAX_OFFSET_STEP = 0.30          # 한 프레임에 허용하는 중심 이동
MAX_HEADING_STEP = 0.45         # rad
PATH_SMOOTHING = 0.6            # 새 측정값 비중
LOST_HOLD_SECONDS = 0.2         # 놓쳐도 이 시간은 직전 경로로 주행. 고속에서 늘리면 이탈한다
RECHECK_FRAMES = 15             # 유실 후 이 프레임 동안 좌우를 바꿔 잡았는지 검사
LOST_SEARCH_SECONDS = 1.5       # 유실 후 이 시간까지 마지막 커브 방향으로 돌며 탐색, 지나면 정지
SEARCH_FORWARD = 8              # 탐색 중 전진 출력 (작게)
SEARCH_TURN = 20                # 탐색 중 회전 출력. 너무 크면 차선을 지나쳐 돈다

# ---------------------------------------------------------------- 현재 차로만 보기 (단위 W)
VIEW_AHEAD = 2.0                # 이보다 먼 바닥(트랙 반대편 등)은 보지 않는다
CORRIDOR_MARGIN = 0.22          # 추적 중: 현재 차로 양쪽 선 바깥으로 이만큼까지만 사용.
                                # 옆 도로 선이 파랑(제외)으로 안 바뀌면 내리고, 커브에서 자기 선이 파랑이 되면 올린다
COLD_HALF_WIDTH = 0.85          # 처음 찾을 때: 차 정면 좌우 이 범위만 사용 (차를 차로 안에 두고 출발)
COLD_AHEAD = 1.3                # 처음 찾을 때 보는 앞쪽 거리

# ---------------------------------------------------------------- 주행
STRAIGHT_SPEED = 45             # 직선 출력. 잘 달리면 5씩 올려 본다
MIN_SPEED = 28                  # 커브/차선이 불확실할 때 출력. 이 밑으로는 줄이지 않는다
SLOW_BEND = 0.25                # 곡률(1/W)이 이보다 작으면 직선 속도
FULL_SLOW_BEND = 0.90           # 곡률이 이 이상이면 MIN_SPEED. 커브 진입이 늦으면 둘 다 내린다
SPEED_UP_PER_S = 15.0           # 커브 탈출 후 가속 (출력/초). 천천히 올린다
SPEED_DOWN_PER_S = 80.0         # 커브 진입 감속 (출력/초). 빠르게 줄인다
# 조향 (예제 코드 방식): 회전 = KP x (기준 줄의 차선 중앙 x - 화면 중앙 x)
STEER_ROW = 300                 # 차선 중앙을 재는 화면 y. 위로 올리면 커브를 일찍, 내리면 늦게 꺾는다
KP = 0.25                       # 민감도: 커브 바깥으로 밀리면 올리고, 직선에서 좌우로 흔들리면 내린다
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
PILLAR_CONFIRM_READS = 2        # 연속 이만큼 가까워야 기둥으로 인정 (잡음 한 번은 무시)
PILLAR_CLEAR_SECONDS = 0.6      # 이 시간 이상 계속 멀어야 기둥을 지나간 것으로 인정
LEFT_MOTOR_PORT, RIGHT_MOTOR_PORT = "E", "F"
PARK_TURN_POWER = 25
PARK_TURN_SECONDS = 0.60
PARK_REVERSE_POWER = -25
PARK_REVERSE_SECONDS = 1.40
PARK_COUNTERTURN_SECONDS = 0.60
PARK_SETTLE_SECONDS = 0.50

SHOW_WINDOWS = True
LOG_COLUMNS = ("time_s", "state", "sides", "offset_W", "heading_deg", "curve_near", "curve_far",
               "center_row", "steer_error_px", "speed", "turn", "left", "right",
               "blue_area", "pillar")
LOG_INTERVAL_SECONDS = 0.5


def clamp(value, low, high):
    return max(low, min(high, value))


def yellow_pixels(bgr):
    """노란 선 후보 픽셀 (255). 보통 노란색(HSV) + 하얗게 뜬 노란색(Lab b)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    low, high = YELLOW_HUE
    normal = cv2.inRange(hsv, (low, *YELLOW_NORMAL_SV), (high, 255, 255))
    b = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 2]
    p_low, p_high = YELLOW_PALE_HUE
    pale = ((b >= YELLOW_LAB_B_MIN) & (hsv[:, :, 2] >= YELLOW_PALE_V_MIN)
            & (hsv[:, :, 0] >= p_low) & (hsv[:, :, 0] <= p_high))
    normal[pale] = 255
    return normal


def set_exposure(cap, value):
    """value=None이면 자동 노출. 카메라에 따라 무시될 수 있다 (v4l2-ctl로도 바꿀 수 있음)."""
    if value is None:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)      # V4L2: 3 = 자동
    else:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)      # V4L2: 1 = 수동
        cap.set(cv2.CAP_PROP_EXPOSURE, float(value))


def _arc(x0, y0, heading, curve, t, side=0.0):
    """(x0, y0)에서 heading 방향으로 곡률 curve 원호를 t만큼 간 점, 오른쪽으로 side 떨어진 곳."""
    half = curve * t / 2
    chord = t * np.sinc(half / np.pi)
    angle = heading + curve * t
    return (x0 + chord * np.sin(heading + half) + side * np.cos(angle),
            y0 + chord * np.cos(heading + half) - side * np.sin(angle))


def _arc_distance(dx, dy, heading, curve):
    """원호 시작점 기준 상대 좌표 -> (좌우 거리, 원호를 따라간 거리, 유효)."""
    c, s = np.cos(heading), np.sin(heading)
    side, ahead = c * dx - s * dy, s * dx + c * dy
    a = curve * (side ** 2 + ahead ** 2) - 2 * side
    distance = -a / (1 + np.sqrt(np.maximum(0.0, 1 + curve * a)))
    if abs(curve) > 1e-6:
        travel = np.arctan2(curve * ahead, 1 - curve * side) / curve
    else:
        travel = ahead
    # 원 중심을 지나 90도 넘게 돌아간 부분은 같은 차로로 보지 않는다.
    valid = (ahead > -0.4) & (1 - curve * side > 0.0)
    return distance, travel, valid


class LaneTracker:
    """중심 경로 (offset, heading, 가까운 곡률, 먼 곡률)를 추적한다. 모두 오른쪽이 +."""

    def __init__(self):
        pitch = np.radians(CAMERA_PITCH_DEG)
        self.sin, self.cos = np.sin(pitch), np.cos(pitch)
        self.y_bottom = 0.0
        # 바닥 앞뒤 거리 0 = ROI 맨 아래 행이 닿는 바닥 (차체에 가려지지 않는 가장 가까운 곳)
        self.y_bottom = self.to_ground(FRAME_WIDTH / 2, ROI_BOTTOM - 1)[1]
        xs, ys = np.meshgrid(np.arange(ROI_LEFT, ROI_RIGHT), np.arange(ROI_TOP, ROI_BOTTOM))
        gx, gy = self.to_ground(xs, ys)
        self.ground_x, self.ground_y = gx.astype(np.float32), gy.astype(np.float32)
        # 행마다 차선 폭 1W가 몇 픽셀인지 -> 허용 선 두께의 절반 (열 벡터, 행 단위)
        b = (np.arange(ROI_TOP, ROI_BOTTOM) - FRAME_HEIGHT / 2) / FOCAL_PX
        depth = self.sin + b * self.cos         # 0 이하면 지평선 위 (바닥이 아님)
        px_per_w = FOCAL_PX * np.maximum(depth, 1e-3) * LANE_WIDTH_PER_HEIGHT
        self.half_thickness = np.maximum(MAX_LINE_THICKNESS_W * px_per_w / 2, 1.0).astype(
            np.float32)[:, None]
        # 바닥 앞쪽 거리는 행에만 의존한다. 너무 먼 행과 지평선 위 행은 통째로 버린다.
        self.far_rows = (depth < 0.02) | (self.ground_y[:, 0] > VIEW_AHEAD)
        self.path = np.zeros(4)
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
        mask = yellow_pixels(frame[ROI_TOP:ROI_BOTTOM, ROI_LEFT:ROI_RIGHT])
        # OPEN은 커브의 얇은 선까지 지우므로 쓰지 않는다. 끊긴 곳만 메운다.
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        self.raw_mask = mask.copy()     # 디버그: 필터 전 HSV 마스크
        mask[self.far_rows] = 0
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

    def lane_corridor(self, mask):
        """현재 주행 차로 안(양쪽 선 + 여유)의 픽셀만 남긴다. 옆 도로/트랙 반대편 선 제거용."""
        index = np.flatnonzero(mask)
        inside = np.zeros(mask.size, np.uint8)
        if index.size:
            x, y = self.ground_x.ravel()[index], self.ground_y.ravel()[index]
            if self.tracking:
                distance, valid = self.lateral(np.column_stack((x, y)), self.path)
                keep = valid & (np.abs(distance) <= self.lane_width / 2 + CORRIDOR_MARGIN)
            else:
                keep = (np.abs(x) <= COLD_HALF_WIDTH) & (y <= COLD_AHEAD)
            inside[index[keep]] = 255
        return inside.reshape(mask.shape)

    # ----- 경로 맞추기
    @staticmethod
    def lateral(points, path):
        """중심 경로(원호 두 개)에서 각 점까지의 좌우 거리와 유효 여부."""
        offset, heading, near, far = path
        distance, travel, valid = _arc_distance(points[:, 0] - offset, points[:, 1], heading, near)
        beyond = travel > PATH_SPLIT
        if beyond.any():
            # 가까운 원호 끝을 지난 점은 먼 원호 기준으로 잰다.
            x1, y1 = _arc(offset, 0.0, heading, near, PATH_SPLIT)
            d2, _, v2 = _arc_distance(points[beyond, 0] - x1, points[beyond, 1] - y1,
                                      heading + near * PATH_SPLIT, far)
            distance = distance.copy()
            distance[beyond], valid[beyond] = d2, v2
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
            prior_weight = np.array([1.5, 1.5 + 60 * short, 0.4 + 60 * short, 0.4 + 60 * short])
            jacobian = np.empty((len(points), 4))
            for k in range(4):
                moved = path.copy()
                moved[k] += step
                jacobian[:, k] = (self.lateral(points, moved)[0] - distance) / step
            weighted = jacobian * weight[:, None]
            matrix = weighted.T @ jacobian + np.diag(prior_weight)
            vector = weighted.T @ error + prior_weight * (path - prior)
            # 두 곡률 차이에 대한 약한 벌점: 근거가 없으면 원호 하나처럼 된다.
            gap = path[2] - path[3]
            matrix[2:, 2:] += CURVE_PAIR_WEIGHT * np.array([[1.0, -1.0], [-1.0, 1.0]])
            vector[2:] += CURVE_PAIR_WEIGHT * np.array([gap, -gap])
            delta = np.clip(np.linalg.solve(matrix, -vector), -0.3, 0.3)
            path += delta
            path[2:] = np.clip(path[2:], -MAX_CURVATURE, MAX_CURVATURE)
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
        # 차로 밖으로 밀렸을 수 있으므로 차로 필터 전의 점을 쓴다.
        points = self.ground_points(self.mask)
        if len(points) < MIN_FIT_POINTS:
            return False
        best = None
        for shift in (-self.lane_width, self.lane_width):
            start = self.path + np.array([shift, 0.0, 0.0, 0.0])
            for curve in (0.0, -0.6, 0.6):
                result = self.refine(points, start + np.array([0.0, 0.0, curve, curve]), start)
                if result is None:
                    continue
                path, support, inlier, distance = result
                spans = [np.ptp(points[side], axis=0).max() if side.sum() >= 6 else 0.0
                         for side in (inlier & (distance < 0), inlier & (distance > 0))]
                if min(spans) > 0.35 and abs(path[0]) < 0.8 and (best is None or support > best[0]):
                    best = (support, path)
        if best is None:
            return False
        self.path, self.sides, self.recheck = best[1], "LR", 0
        return True

    def track(self, frame):
        mask = self.yellow_mask(frame)
        self.lane_mask = self.lane_corridor(mask)
        points = self.ground_points(self.lane_mask)
        self.mask, self.points, self.sides, self.width = mask, points, "--", None
        if len(points) < (MIN_TRACK_POINTS if self.tracking else MIN_FIT_POINTS):
            return False

        starts = [self.path]
        # 앞에 커브가 나타남(먼 곡률만 변화) / 커브 전체(두 곡률 함께 변화)
        ahead = (-1.2, 1.2)
        curves = (-0.6, 0.6) if self.tracking else (-1.2, -0.6, 0.6, 1.2)
        starts += [self.path + np.array([0.0, 0.0, 0.0, c]) for c in ahead]
        starts += [self.path + np.array([0.0, 0.0, c, c]) for c in curves]
        if not self.tracking:
            starts.append(np.zeros(4))
            starts += [self.path + np.array([0.0, h, 0.0, 0.0]) for h in (-0.4, 0.4)]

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
            score = (support - 15 * abs(change[0]) - 6 * abs(change[1])
                     - 3 * abs(change[2]) - 1.5 * abs(change[3]))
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
            if np.abs(path[2:]).max() < 0.3 and min(np.ptp(points[left], axis=0).max(),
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
        offset, heading, near, far = self.path
        t = np.asarray(distance, dtype=float)
        x, y = _arc(offset, 0.0, heading, near, np.minimum(t, PATH_SPLIT), side)
        x1, y1 = _arc(offset, 0.0, heading, near, PATH_SPLIT)
        x2, y2 = _arc(x1, y1, heading + near * PATH_SPLIT, far, np.maximum(t - PATH_SPLIT, 0.0), side)
        beyond = t > PATH_SPLIT
        return np.where(beyond, x2, x), np.where(beyond, y2, y)

    def bend(self):
        """보이는 경로에서 가장 큰 곡률 (속도 조절용). 먼 곡률이 커지면 커브 전에 감속한다."""
        return float(np.abs(self.path[2:]).max())

    def center_x_at_row(self, row):
        """추적한 차선 중앙이 화면 row 줄을 지나는 x 픽셀. 화면 옆으로 빠지면 그쪽으로 큰 값."""
        t = np.linspace(0.0, VIEW_AHEAD + 1.0, 120)
        x, y = self.along(t)
        u, v = self.to_image(x, y)
        u, v = u[y > -0.3], v[y > -0.3]
        # 앞으로 갈수록 화면 위(v 감소). row를 처음 지나는 곳을 보간한다.
        cross = np.flatnonzero((v[:-1] >= row) & (v[1:] < row))
        if cross.size:
            k = cross[0]
            r = (v[k] - row) / (v[k] - v[k + 1])
            return float(u[k] + r * (u[k + 1] - u[k]))
        # 경로가 그 줄에 닿기 전에 화면 옆으로 휘어 나가면 가장 가까운 점 (급커브)
        return float(u[np.argmin(np.abs(v - row))])

    def draw(self, frame):
        view = frame.copy()
        roi = view[ROI_TOP:ROI_BOTTOM, ROI_LEFT:ROI_RIGHT]
        roi[self.mask > 0] = (255, 120, 0)          # 파랑: 노란색이지만 현재 차로 밖이라 제외
        roi[self.lane_mask > 0] = (255, 0, 255)     # 보라: 차선 계산에 사용
        t = np.linspace(0, min(1.8, VIEW_AHEAD), 40)
        half = self.lane_width / 2
        # 회색: 현재 차로로 인정하는 범위 (이 밖의 노란 픽셀은 무시)
        if self.tracking:
            for side in (-half - CORRIDOR_MARGIN, half + CORRIDOR_MARGIN):
                u, v = self.to_image(*self.along(t, side))
                line = np.clip(np.column_stack((u, v)), -5000, 5000).astype(np.int32)
                cv2.polylines(view, [line], False, (160, 160, 160), 1)
        else:
            corners = [(-COLD_HALF_WIDTH, 0), (-COLD_HALF_WIDTH, COLD_AHEAD),
                       (COLD_HALF_WIDTH, COLD_AHEAD), (COLD_HALF_WIDTH, 0)]
            u, v = self.to_image(*np.array(corners).T)
            cv2.polylines(view, [np.column_stack((u, v)).astype(np.int32)], True, (160, 160, 160), 1)
        # 초록: 실제로 보이는 선, 주황: 차선 폭으로 복원한 선, 빨강: 주행 중심
        seen, guessed = (0, 255, 0), (0, 165, 255)
        for side, color in ((-half, seen if "L" in self.sides else guessed), (0.0, (0, 0, 255)),
                            (half, seen if "R" in self.sides else guessed)):
            u, v = self.to_image(*self.along(t, side))
            line = np.clip(np.column_stack((u, v)), -5000, 5000).astype(np.int32)
            cv2.polylines(view, [line], False, color, 2)
        return view

    def draw_mask(self):
        """HSV 마스크. 흰색=사용, 파랑=현재 차로 밖이라 제외, 빨강=두께/크기/거리 필터가 제거."""
        view = np.zeros((*self.raw_mask.shape, 3), np.uint8)
        view[self.raw_mask > 0] = (0, 0, 255)
        view[self.mask > 0] = (255, 120, 0)
        view[self.lane_mask > 0] = (255, 255, 255)
        far = np.flatnonzero(~self.far_rows)
        if far.size and far[0] > 0:                 # 이 선 위쪽은 너무 멀어서 보지 않음
            cv2.line(view, (0, int(far[0])), (view.shape[1] - 1, int(far[0])), (0, 0, 160), 1)
        cv2.putText(view, "white=used  blue=outside lane  red=filtered", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        return view


class VisionParkingDrive:
    def __init__(self, replay=None, record=None):
        self.replay = replay
        self.motors = self.distance = self.writer = None
        self.log_file = self.log = None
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
            set_exposure(self.cap, CAMERA_EXPOSURE)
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
        # 진단 기록: --record run.avi -> run.csv, --replay run.avi -> run_result.csv
        log_path = (os.path.splitext(record)[0] + ".csv" if record else
                    os.path.splitext(replay)[0] + "_result.csv" if replay else None)
        if log_path:
            self.log_file = open(log_path, "w", newline="")
            self.log = csv.writer(self.log_file)
            self.log.writerow(LOG_COLUMNS)
            print(f"프레임 기록: {log_path}")

        self.reset_state()

    def reset_state(self):
        """주행 상태 초기화 (테스트에서 카메라 없이 쓸 수 있게 분리)."""
        self.tracker = LaneTracker()
        self.last_seen = None
        self.previous_time = None
        self.turn_command = 0.0
        self.speed_command = float(MIN_SPEED)
        self.steer_error = 0.0          # 기준 줄에서 차선 중앙 - 화면 중앙 (픽셀, 오른쪽 +)
        self.search_dir = 0             # 유실 시 돌 방향 (+1 오른쪽, -1 왼쪽, 0 모름 -> 정지)
        self.lane_found = False
        self.drive_state = "wait"       # track / hold / search / stop / wait
        self.pillar_state = "WAIT_FIRST"
        self.near_reads = 0
        self.clear_since = None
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
        y2 = min(y2, ROI_BOTTOM)                    # 차체의 파란 부품은 보지 않는다
        hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, BLUE_LOWER, BLUE_UPPER)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        largest = max((int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, count)), default=0)
        self.blue_hits = self.blue_hits + 1 if largest >= BLUE_MIN_AREA else 0
        return self.blue_hits >= BLUE_CONFIRM_FRAMES, largest

    def read_distance_cm(self):
        """거리(cm). 값이 없거나(None/-1) 읽기 오류면 None. 예외를 밖으로 내지 않는다."""
        try:
            cm = self.distance.get_distance_cm()
            cm = float(cm)
        except Exception:
            return None
        return cm if cm > 0 else None

    def update_pillar_sequence(self, now):
        """첫 기둥 감지 -> 0.6초 이상 벗어남 -> 두 번째 기둥 감지면 True."""
        if self.distance is None:
            return False
        cm = self.read_distance_cm()
        near = cm is not None and cm < PILLAR_NEAR_CM
        self.near_reads = self.near_reads + 1 if near else 0
        confirmed = self.near_reads >= PILLAR_CONFIRM_READS
        if self.pillar_state == "WAIT_FIRST" and confirmed:
            self.pillar_state, self.clear_since = "PASS_FIRST", None
            print(f"첫 번째 기둥 감지 ({cm:.1f} cm), 통과 확인 중")
        elif self.pillar_state == "PASS_FIRST":
            if near:
                self.clear_since = None
            elif self.clear_since is None:
                self.clear_since = now
            elif now - self.clear_since >= PILLAR_CLEAR_SECONDS:
                self.pillar_state, self.near_reads = "WAIT_SECOND", 0
                print("첫 기둥을 지나감. 두 번째 기둥 대기")
        elif self.pillar_state == "WAIT_SECOND" and confirmed:
            print(f"두 번째 기둥 감지 ({cm:.1f} cm): 주차 동작 시작")
            return True
        return False

    def drive_lane(self, frame, now):
        """차선을 추적해 모터를 구동하고 (왼쪽, 오른쪽) 명령을 돌려준다."""
        dt = 0.07 if self.previous_time is None else clamp(now - self.previous_time, 0.01, 0.20)
        self.previous_time = now
        found = self.tracker.update(frame)
        self.lane_found = found
        if found:
            self.last_seen = now
        lost_for = 0.0 if found else (float("inf") if self.last_seen is None else now - self.last_seen)

        if lost_for > LOST_HOLD_SECONDS:
            self.speed_command, self.turn_command = float(MIN_SPEED), 0.0
            if self.last_seen is not None and lost_for <= LOST_SEARCH_SECONDS and self.search_dir:
                # 마지막으로 믿을 수 있던 커브 방향으로 천천히 돌며 다시 찾는다.
                if self.tracker.tracking:
                    self.tracker.reset()            # 차 정면 범위에서 새로 찾기
                self.drive_state = "search"
                left = int(round(SEARCH_FORWARD + self.search_dir * SEARCH_TURN))
                right = int(round(SEARCH_FORWARD - self.search_dir * SEARCH_TURN))
                if self.motors is not None:
                    self.motors.start_tank(left, right)
                message = f"차선 유실: {'오른쪽' if self.search_dir > 0 else '왼쪽'}으로 돌며 탐색"
            else:
                # 한 번도 못 찾았거나 탐색 시간이 지나면 정지. 차선이 다시 보이면 이어서 달린다.
                self.drive_state = "stop" if self.last_seen is not None else "wait"
                self.stop_motors()
                if self.tracker.tracking:
                    self.tracker.reset()
                left = right = 0
                message = "차선을 못 찾음: 안전 정지"
            if now - self.last_log >= LOG_INTERVAL_SECONDS:
                print(message)
                self.last_log = now
            return left, right
        self.drive_state = "track" if found else "hold"

        # 예제 코드(03_vision_drive/14_vision_drive.py)와 같은 조향:
        #   오차 = 기준 줄에서 차선 중앙 x - 화면 중앙 x (픽셀), 회전 = KP x 오차
        # 차선 중앙은 추적한 경로에서 구하므로 한쪽 선만 보여도 기억한 폭으로 이어진다.
        center_x = self.tracker.center_x_at_row(STEER_ROW)
        self.steer_error = clamp(center_x - FRAME_WIDTH / 2, -FRAME_WIDTH, FRAME_WIDTH)
        if found:
            # 유실 시 탐색 방향: 마지막 오차 방향, 거의 0이면 먼 경로가 휘는 방향
            hint = self.steer_error if abs(self.steer_error) > 15 else 40 * self.tracker.path[3]
            if abs(hint) > 2:
                self.search_dir = 1 if hint > 0 else -1
        # 곡률이 클수록 느리게: SLOW_BEND 이하 = 직선 속도, FULL_SLOW_BEND 이상 = MIN_SPEED
        slow = clamp((self.tracker.bend() - SLOW_BEND) / (FULL_SLOW_BEND - SLOW_BEND), 0.0, 1.0)
        desired = STRAIGHT_SPEED - slow * (STRAIGHT_SPEED - MIN_SPEED)
        if not found:
            desired = MIN_SPEED                     # 직전 경로로 버티는 중
        elif self.tracker.sides != "LR":
            desired = min(desired, (STRAIGHT_SPEED + MIN_SPEED) / 2)   # 한쪽 선만 보이면 조심
        self.speed_command += clamp(desired - self.speed_command,
                                    -SPEED_DOWN_PER_S * dt, SPEED_UP_PER_S * dt)
        self.turn_command = KP * self.steer_error
        left = int(round(clamp(self.speed_command + self.turn_command + LEFT_TRIM, -100, 100)))
        right = int(round(clamp(self.speed_command - self.turn_command + RIGHT_TRIM, -100, 100)))
        if self.motors is not None:
            self.motors.start_tank(left, right)

        if now - self.last_log >= LOG_INTERVAL_SECONDS:
            offset, heading, near, far = self.tracker.path
            width = "" if self.tracker.width is None else f", 폭={self.tracker.width:.2f}W"
            print(f"차선[{self.tracker.sides}] 중심={offset:+.2f}W, 방향={np.degrees(heading):+.0f}도, "
                  f"곡률={near:+.2f}/{far:+.2f}{width}, 조향={self.turn_command:+.1f}, L/R={left}/{right}"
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
            if self.update_pillar_sequence(now):
                self.parking_maneuver()
                break

            left, right = self.drive_lane(frame, now)
            if self.log is not None:
                offset, heading, near, far = self.tracker.path
                self.log.writerow([f"{now:.3f}", self.drive_state, self.tracker.sides,
                                   f"{offset:+.3f}", f"{np.degrees(heading):+.1f}", f"{near:+.3f}",
                                   f"{far:+.3f}", STEER_ROW, f"{self.steer_error:+.1f}", f"{self.speed_command:.1f}",
                                   f"{self.turn_command:+.1f}", left, right, blue_area,
                                   self.pillar_state])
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
        cv2.rectangle(view, (x1, y1), (x2, min(y2, ROI_BOTTOM - 1)), (255, 0, 0), 1)
        offset, heading, near, far = self.tracker.path
        lines = (f"lane[{self.tracker.sides}] L/R={left}/{right}",
                 f"offset={offset:+.2f}W head={np.degrees(heading):+.0f}deg curve={near:+.2f}/{far:+.2f}",
                 f"err={self.steer_error:+.0f}px speed={self.speed_command:.0f} "
                 f"turn={self.turn_command:+.1f} {self.drive_state}",
                 f"blue={blue_area}px pillar={self.pillar_state}")
        for i, text in enumerate(lines):
            cv2.putText(view, text, (10, 28 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        # 조향 기준 줄(흰 선), 차선 중앙(파란 원), 화면 중앙(흰 원): 둘 사이 거리가 오차
        cv2.line(view, (0, STEER_ROW), (FRAME_WIDTH - 1, STEER_ROW), (255, 255, 255), 1)
        lane_x = int(clamp(FRAME_WIDTH / 2 + self.steer_error, 0, FRAME_WIDTH - 1))
        cv2.circle(view, (lane_x, STEER_ROW), 8, (255, 0, 0), -1)
        cv2.circle(view, (FRAME_WIDTH // 2, STEER_ROW), 5, (255, 255, 255), -1)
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
            if self.log_file is not None:
                self.log_file.close()
            if self.result is not None:
                self.result.release()
            elif SHOW_WINDOWS:
                cv2.destroyAllWindows()


def fit_line_x(mask, x_offset):
    """마스크의 노란 픽셀로 x = p*y + q 직선을 맞춘다 (먼 점 제외 후 다시 맞춤)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 200:
        return None
    xs = xs + x_offset
    p, q = np.polyfit(ys, xs, 1)
    near = np.abs(xs - (p * ys + q)) < 15
    if near.sum() < 150:
        return None
    return np.polyfit(ys[near], xs[near], 1)


def calibrate(source=None):
    """직선 차로 가운데에 차를 똑바로 두고 실행한다. 모터는 움직이지 않는다.

    좌우 노란 선의 소실점 높이로 카메라 숙임 각도를, 화면 맨 아래에서 두 선 사이
    픽셀 폭으로 '차선 폭 / 카메라 높이'를 구한다. 다른 도로 선이 안 보이게 둔다.
    """
    cap = cv2.VideoCapture(CAMERA_INDEX if source is None else source)
    if not cap.isOpened():
        raise RuntimeError("카메라(또는 영상 파일)를 열 수 없습니다.")
    if source is None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    pitches, ratios, vanish_x = [], [], []
    if source is None:
        set_exposure(cap, CAMERA_EXPOSURE)
    # 차체를 피해 ROI_BOTTOM 위쪽 일부만 쓴다. 폭은 맨 아래 행까지 직선을 연장해 잰다.
    top, bottom, mid = min(FRAME_HEIGHT // 2, ROI_BOTTOM - 120), FRAME_HEIGHT - 1, FRAME_WIDTH // 2
    for _ in range(60):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        if FLIP_HORIZONTAL and source is None:
            frame = cv2.flip(frame, 1)
        mask = yellow_pixels(frame)
        mask[:top] = 0                          # 가까운 아래쪽만 사용
        mask[ROI_BOTTOM:] = 0                   # 차체 제외
        left, right = fit_line_x(mask[:, :mid], 0), fit_line_x(mask[:, mid:], mid)
        if SHOW_WINDOWS:
            view = frame.copy()
            for fit in (left, right):
                if fit is not None:
                    p, q = fit
                    cv2.line(view, (int(p * top + q), top), (int(p * bottom + q), bottom), (0, 0, 255), 2)
            cv2.imshow("Calibrate", view)
            cv2.waitKey(1)
        if left is None or right is None or abs(left[0] - right[0]) < 1e-3:
            continue
        vy = (right[1] - left[1]) / (left[0] - right[0])
        width = (right[0] - left[0]) * bottom + (right[1] - left[1])
        pitch = np.arctan((FRAME_HEIGHT / 2 - vy) / FOCAL_PX)
        depth = np.sin(pitch) + (bottom - FRAME_HEIGHT / 2) / FOCAL_PX * np.cos(pitch)
        pitches.append(np.degrees(pitch))
        ratios.append(width / (FOCAL_PX * depth))
        vanish_x.append(left[0] * vy + left[1])
    cap.release()
    if SHOW_WINDOWS:
        cv2.destroyAllWindows()
    if len(pitches) < 5:
        print("양쪽 노란 선을 찾지 못했습니다. 차를 직선 차로 가운데에 두고 다시 실행하세요.")
        return
    pitch, ratio = float(np.median(pitches)), float(np.median(ratios))
    horizon = FRAME_HEIGHT / 2 - FOCAL_PX * np.tan(np.radians(pitch))
    print(f"측정 {len(pitches)}프레임. 파일 위쪽 값을 이렇게 바꾸세요:")
    print(f"  CAMERA_PITCH_DEG = {pitch:.1f}")
    print(f"  LANE_WIDTH_PER_HEIGHT = {ratio:.3f}")
    print(f"(흔들림: 각도 ±{np.std(pitches):.1f}도, 폭 ±{np.std(ratios):.3f}. 크면 차를 고정하고 다시)")
    print(f"지평선은 화면 y={horizon:.0f}. ROI_TOP({ROI_TOP})은 이보다 아래여야 합니다.")
    shift = float(np.median(vanish_x)) - FRAME_WIDTH / 2
    if abs(shift) > 25:
        print(f"주의: 소실점이 가운데서 {shift:+.0f}px 벗어남. 차가 비스듬하거나 카메라가 돌아가 있습니다.")


def tune_color(source=None):
    """슬라이더로 노란색 값과 노출을 맞춘다. q를 누르면 파일에 넣을 값을 출력한다. 모터는 안 쓴다."""
    global YELLOW_HUE, YELLOW_NORMAL_SV, YELLOW_LAB_B_MIN, YELLOW_PALE_V_MIN
    cap = cv2.VideoCapture(CAMERA_INDEX if source is None else source)
    if not cap.isOpened():
        raise RuntimeError("카메라(또는 영상 파일)를 열 수 없습니다.")
    win = "Color tune (q: 끝)"
    cv2.namedWindow(win)
    bars = (("H low", YELLOW_HUE[0], 179), ("H high", YELLOW_HUE[1], 179),
            ("S min", YELLOW_NORMAL_SV[0], 255), ("V min", YELLOW_NORMAL_SV[1], 255),
            ("Lab b min", YELLOW_LAB_B_MIN, 255), ("pale V min", YELLOW_PALE_V_MIN, 255),
            ("exposure (0=auto)", int(CAMERA_EXPOSURE or 0), 1000))
    for name, value, top in bars:
        cv2.createTrackbar(name, win, int(value), top, lambda _: None)
    exposure = None
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            if source is None:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)     # 영상 파일은 반복 재생
            continue
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        if FLIP_HORIZONTAL and source is None:
            frame = cv2.flip(frame, 1)
        get = lambda n: cv2.getTrackbarPos(n, win)
        YELLOW_HUE = (get("H low"), get("H high"))
        YELLOW_NORMAL_SV = (get("S min"), get("V min"))
        YELLOW_LAB_B_MIN, YELLOW_PALE_V_MIN = get("Lab b min"), get("pale V min")
        wanted = get("exposure (0=auto)") or None
        if source is None and wanted != exposure:
            set_exposure(cap, wanted)
            exposure = wanted
        mask = yellow_pixels(frame)
        mask[:ROI_TOP] = 0
        mask[ROI_BOTTOM:] = 0
        view = frame.copy()
        view[mask > 0] = (255, 0, 255)
        cv2.rectangle(view, (0, ROI_TOP), (FRAME_WIDTH - 1, ROI_BOTTOM - 1), (0, 255, 0), 1)
        cv2.putText(view, "magenta = yellow line. carpet must stay unmarked", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow(win, np.hstack((cv2.resize(view, (480, 360)),
                                   cv2.resize(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), (480, 360)))))
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    print("파일 위쪽 값을 이렇게 바꾸세요:")
    print(f"  YELLOW_HUE = {YELLOW_HUE}")
    print(f"  YELLOW_NORMAL_SV = {YELLOW_NORMAL_SV}")
    print(f"  YELLOW_LAB_B_MIN = {YELLOW_LAB_B_MIN}")
    print(f"  YELLOW_PALE_V_MIN = {YELLOW_PALE_V_MIN}")
    print(f"  CAMERA_EXPOSURE = {exposure}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replay", help="모터 없이 확인할 영상 파일")
    parser.add_argument("--record", help="카메라 영상을 저장할 .avi 파일")
    parser.add_argument("--calibrate", nargs="?", const="", metavar="VIDEO",
                        help="카메라 보정값 계산 (영상 파일을 주면 그 영상으로)")
    parser.add_argument("--tune-color", nargs="?", const="", metavar="VIDEO",
                        help="노란색/노출 값 맞추기 (화면 필요)")
    args = parser.parse_args()
    if args.tune_color is not None:
        tune_color(args.tune_color or None)
        return
    if args.calibrate is not None:
        calibrate(args.calibrate or None)
        return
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