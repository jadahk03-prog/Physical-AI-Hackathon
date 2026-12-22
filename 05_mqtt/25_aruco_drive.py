# 25. 비전 주행 + ArUco 마커 명령
# ID 0 = 멈춤 3초, ID 1 = 천천히, ID 2 = 빠르게. 위쪽 "설정값"을 고치며 주행하세요. 종료: Ctrl+C
import time
import cv2
import numpy as np
from HandsON_BuildHat_API import MotorPair

# ---------------- 설정값 ----------------
ROI_TOP, ROI_BOTTOM = 270, 450        # 화면에서 볼 부분 (3차시 11번에서 찾은 값)
LOWER = np.array([20, 80, 120])       # 노란색 아래 H, S, V (3차시 12번에서 찾은 값)
UPPER = np.array([40, 255, 255])      # 노란색 위 H, S, V
SPEED = 20                            # 기본 속도
KP = 0.25                             # 민감도: 크면 많이 꺾음
SHOW = False                          # True면 라인 화면(camera, mask)도 보기
SLOW_SPEED = 10                       # ID 1 마커를 보면 이 속도
FAST_SPEED = 25                       # ID 2 마커를 보면 이 속도
MARKER_SIZE = 80                      # 마커가 이 크기(픽셀)보다 크면 "가까이 왔다"
COOLDOWN = 3                          # 같은 마커에 다시 반응하지 않는 시간(초)
motors = MotorPair('E', 'F')          # 모터: 왼쪽 E, 오른쪽 F


# ---------------- 카메라 켜기 ----------------
def open_camera():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # 빠르게
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                             # 가장 최근 사진만
    for _ in range(10):                                             # 처음 몇 장은 버림
        cap.read()
    return cap


# ---------------- ROI 자르기 + 노란색만 남기기 ----------------
def make_mask(frame):
    roi = frame[ROI_TOP:ROI_BOTTOM]                       # ROI 자르기
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)            # HSV로 바꾸기
    mask = cv2.inRange(hsv, LOWER, UPPER)                 # 노란색만 흰색
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))   # 작은 점 지우기
    return roi, mask


# ---------------- 컨투어로 라인 위치 찾기 ----------------
def find_lines(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    center = mask.shape[1] // 2
    left_x = right_x = None
    for c in contours:
        if cv2.contourArea(c) < 300:              # 작은 덩어리는 잡음
            continue
        x, y, w, h = cv2.boundingRect(c)
        if h < mask.shape[0] * 0.3:               # 세로로 짧은 덩어리는 빛 반사
            continue
        M = cv2.moments(c)
        cx = int(M["m10"] / M["m00"])             # 덩어리의 무게중심 x
        if cx < center:
            if left_x is None or cx > left_x:
                left_x = cx
        elif right_x is None or cx < right_x:
            right_x = cx
    return left_x, right_x


# ---------------- 오차 계산 ----------------
lane_width = 380        # 두 라인 사이 거리(픽셀), 자동으로 고쳐짐


def get_error(left_x, right_x, width):
    global lane_width
    if left_x is not None and right_x is not None:   # 둘 다 보이면
        lane_width = right_x - left_x                 # 폭을 기억하고 가운데 계산
        center = (left_x + right_x) // 2
    elif left_x is not None:                          # 왼쪽만 보이면 (코너)
        center = left_x + lane_width // 2             # 기억한 폭으로 가운데 추정
    elif right_x is not None:                         # 오른쪽만 보이면 (코너)
        center = right_x - lane_width // 2
    else:
        return None                                   # 하나도 안 보이면 멈춤
    return center - width // 2


# ---------------- 한 번 주행 ----------------
def lane_drive(speed, kp):
    """사진 한 장을 보고 모터를 한 번 움직이고, 그 사진을 돌려줍니다."""
    ret, frame = cap.read()                   # 사진 한 장
    if not ret:
        return None
    roi, mask = make_mask(frame)              # 노란색만 남기기
    left_x, right_x = find_lines(mask)        # 라인 위치
    error = get_error(left_x, right_x, roi.shape[1])   # 오차

    if error is None:
        motors.stop()                         # 라인이 안 보이면 멈춤
    else:
        turn = int(error * kp)                # P제어: 오차 x 민감도만큼 꺾기
        left = max(-100, min(100, speed + turn))
        right = max(-100, min(100, speed - turn))
        motors.start_tank(left, right)

    if SHOW:                                  # 라인 화면 보기
        view = frame.copy()
        cv2.rectangle(view, (0, ROI_TOP), (view.shape[1], ROI_BOTTOM), (0, 255, 0), 2)
        for x in (left_x, right_x):
            if x is not None:
                cv2.circle(view, (x, (ROI_TOP + ROI_BOTTOM) // 2), 8, (255, 0, 0), -1)
        cv2.imshow("camera", view)
        cv2.imshow("mask", mask)
        cv2.waitKey(1)
    return frame


# ---------------- ArUco 마커 ----------------
detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                   cv2.aruco.DetectorParameters())


def find_marker(frame):
    """가까이 있는 마커 번호를 돌려줍니다 (없으면 None)"""
    corners, ids, _ = detector.detectMarkers(frame)
    if ids is None:
        return None
    cv2.aruco.drawDetectedMarkers(frame, corners, ids)
    for i, marker_id in enumerate(ids.flatten()):
        c = corners[i][0]
        if c[:, 0].max() - c[:, 0].min() > MARKER_SIZE:   # 마커가 크면 = 가까이 왔다
            return int(marker_id)
    return None


# ---------------- 메인 코드 ----------------
cap = open_camera()
speed = SPEED
last_id, last_time = None, 0

try:
    while True:
        frame = lane_drive(speed, KP)         # 한 번 주행하고 사진 받기
        if frame is None:
            continue

        marker_id = find_marker(frame)
        if marker_id is not None and not (marker_id == last_id and time.time() - last_time < COOLDOWN):
            last_id, last_time = marker_id, time.time()
            print("마커:", marker_id)
            if marker_id == 0:                # 멈춤 3초
                motors.stop()
                time.sleep(3)
                last_time = time.time()
            elif marker_id == 1:              # 천천히
                speed = SLOW_SPEED
            elif marker_id == 2:              # 빠르게
                speed = FAST_SPEED
            # elif marker_id == 3:   ← 새 동작을 추가해 보세요

        cv2.putText(frame, f"speed {speed}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Road + ArUco", frame)
        cv2.waitKey(1)
except KeyboardInterrupt:
    print("Ctrl+C -> 정지")
finally:
    motors.stop()
    cap.release()
    cv2.destroyAllWindows()
