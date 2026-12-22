# 20. 비전 주행 + YOLO 표지판에서 멈추기 + 빨강 라인 정지
# 위쪽 "설정값"을 고치며 주행하세요. 종료: Ctrl+C
import os
import time
import cv2
import numpy as np
from ultralytics import YOLO
from HandsON_BuildHat_API import MotorPair, ColorSensor

# ---------------- 설정값 ----------------
ROI_TOP, ROI_BOTTOM = 270, 450        
LOWER = np.array([20, 80, 120])       #  H, S, V 
UPPER = np.array([40, 255, 255])      # H, S, V
SPEED = 20                            
KP = 0.25                             
SHOW = False                          
MODEL = "best.pt"                     
STOP_LABEL = "figure"              # Roboflow 클래스 이름
SIGN_BOX_W = 50                      # 박스가 이보다 크면 "가까이 왔다"
STOP_TIME = 3                         # 표지판 앞에서 멈추는 시간(초)
COOLDOWN = 4                          # 다시 출발한 뒤 같은 표지판 무시(초)
motors = MotorPair('E', 'F')          
color = ColorSensor('A')              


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


# ---------------- YOLO 표지판 ----------------
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL)   # 이 파일이 있는 폴더에서 찾기
if not os.path.exists(path):
    raise SystemExit(f"{MODEL} 파일이 없습니다. 이 폴더에 넣었는지 확인하세요.")
model = YOLO(path, task="detect")


def find_sign(frame):
    """가까이 있는 표지판 이름을 돌려줍니다 (없으면 None)"""
    results = model(frame, conf=0.5, imgsz=320, verbose=False)
    for box in results[0].boxes:
        label = model.names[int(box.cls)]
        x, y, w, h = [int(v) for v in box.xywh[0]]
        cv2.rectangle(frame, (x - w // 2, y - h // 2), (x + w // 2, y + h // 2), (0, 0, 255), 2)
        cv2.putText(frame, f"{label} {w}", (x - w // 2, y - h // 2 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if w > SIGN_BOX_W:                    # 박스가 크면 = 가까이 왔다
            return label
    return None


# ---------------- 메인 코드 ----------------
cap = open_camera()
count = 0
ignore_until = 0

try:
    while True:
        frame = lane_drive(SPEED, KP)         # 한 번 주행하고 사진 받기
        if frame is None:
            continue
        count += 1

        if color.get_color() == "red":        # 빨강 라인이면 끝
            print("red line -> stop")
            break

        if count % 3 == 0 and time.time() > ignore_until:     # 3장에 한 번 YOLO
            if find_sign(frame) == STOP_LABEL:                 # 멈춤 표지판이 가까우면
                print("STOP!")
                motors.stop()
                cv2.putText(frame, "detect", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)   # 화면에 detect 표시
                cv2.imshow("Road + YOLO", frame)                # 글자 쓴 화면 보여주기
                cv2.waitKey(1)
                time.sleep(STOP_TIME)                          # 멈췄다가
                ignore_until = time.time() + COOLDOWN          # 다시 출발
                continue

        cv2.imshow("Road + YOLO", frame)
        cv2.waitKey(1)
except KeyboardInterrupt:
    print("Ctrl+C -> 정지")
finally:
    motors.stop()
    cap.release()
    cv2.destroyAllWindows()
