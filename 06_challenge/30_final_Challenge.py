# 30. Final 챌린지
# 비전 주행(3차시) + YOLO 표지판(4차시) + ArUco·MQTT 풍차(5차시) + 주차(2차시)
# 위쪽 "설정값"을 우리 팀 트랙에 맞게 고치세요. 종료: Ctrl+C
import os
import time
import threading
import cv2
import numpy as np
import paho.mqtt.client as mqtt
from ultralytics import YOLO
from HandsON_BuildHat_API import MotorPair
from mqtt_config import BROKER, PORT, TEAM

# ---------------- 설정값 ----------------
ROI_TOP, ROI_BOTTOM = 270, 450        # 화면에서 볼 부분 (3차시 11번에서 찾은 값)
LOWER = np.array([20, 80, 120])       # 노란색 아래 H, S, V (3차시 12번에서 찾은 값)
UPPER = np.array([40, 255, 255])      # 노란색 위 H, S, V
SPEED = 20                            # 기본 속도
KP = 0.25                             # 민감도: 크면 많이 꺾음
SHOW = False                          # True면 라인 화면(camera, mask)도 보기
MODEL = "best.pt"                     # YOLO 모델 파일 (4차시에서 학습한 것)
STOP_LABEL = "stop-sign"              # Roboflow 클래스 이름 (멈춤 표지판)
PARK_LABEL = "park"                   # Roboflow 클래스 이름 (주차 표지판)
SIGN_BOX_W = 120                      # 표지판 박스가 이보다 크면 "가까이 왔다"
STOP_TIME = 3                         # 멈춤 표지판에서 기다리는 시간(초)
TARGET_ID = 1                         # 풍차 앞 ArUco 마커 번호 (4X4)
MARKER_SIZE = 80                      # 마커가 이 크기보다 크면 멈춤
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


# ---------------- MQTT (팀원과 비밀번호 주고받기) ----------------
REQUEST_TOPIC = f"{TEAM}/request"     # 로봇 → 팀원: "team01 connect"
VERIFY_TOPIC = f"{TEAM}/verify"       # 로봇 → 팀원: 들은 비밀번호
RESULT_TOPIC = f"{TEAM}/result"       # 팀원 → 로봇: "GO" 또는 "FAIL"
result = {"msg": None}
got_result = threading.Event()


def on_connect(client, userdata, flags, reason_code, properties):
    client.subscribe(RESULT_TOPIC)
    print(f"브로커 {BROKER} 연결 ({TEAM})")


def on_message(client, userdata, msg):
    result["msg"] = msg.payload.decode().strip()
    got_result.set()


mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
mqtt_client.on_connect = on_connect
mqtt_client.on_message = on_message
mqtt_client.connect(BROKER, PORT)
mqtt_client.loop_start()              # 주행하는 동안에도 메시지를 받도록


def mqtt_sequence():
    """연결 메시지 보내기 → 비밀번호 입력 → GO를 받으면 끝"""
    expected = f"{TEAM} connect"
    while True:
        text = input(f"연결 메시지를 입력하세요 ('{expected}'): ").strip()
        if text == expected:
            mqtt_client.publish(REQUEST_TOPIC, text)
            break
        print("형식이 틀렸습니다. 다시!\n")
    print("팀원에게 비밀번호를 물어보세요!")
    while True:
        password = input("들은 비밀번호: ").strip()
        got_result.clear()
        mqtt_client.publish(VERIFY_TOPIC, password)
        if not got_result.wait(timeout=15):
            print("응답이 없습니다. 팀원 프로그램이 켜져 있는지 확인하세요.")
            continue
        if result["msg"] == "GO":
            print("통과! 다시 출발합니다.\n")
            return
        print("틀렸습니다. 다시 입력하세요.\n")


# ---------------- 주차 (2차시 코드를 우리 트랙에 맞게) ----------------
def parking():
    motors.move_tank(70, -25, 25)             # 차 머리를 돌리고
    time.sleep(1)
    motors.move_tank(360, -25, -25)           # 뒤로 들어가서
    time.sleep(1)
    motors.move_tank(-70, -25, 25)            # 다시 똑바로
    motors.stop()


# ---------------- 메인 코드 ----------------
cap = open_camera()
count = 0
ignore_sign_until = 0
wind_done = False

try:
    while True:
        frame = lane_drive(SPEED, KP)         # 한 번 주행하고 사진 받기
        if frame is None:
            continue
        count += 1

        # 1) 풍차 앞 마커 → MQTT 미션 (한 번만)
        if not wind_done and find_marker(frame) == TARGET_ID:
            motors.stop()
            print(f"\n마커 ID {TARGET_ID} 발견! 풍차 미션 시작")
            mqtt_sequence()
            wind_done = True
            continue

        # 2) 3장에 한 번 YOLO 표지판
        if count % 3 == 0 and time.time() > ignore_sign_until:
            sign = find_sign(frame)
            if sign == STOP_LABEL:            # 멈춤 표지판
                print("STOP!")
                motors.stop()
                time.sleep(STOP_TIME)
                ignore_sign_until = time.time() + 4
                continue
            elif sign == PARK_LABEL:          # 주차 표지판
                print("주차 시작")
                motors.stop()
                parking()
                print("주차 완료. 챌린지 끝!")
                break

        cv2.imshow("Final Challenge", frame)
        cv2.waitKey(1)
except KeyboardInterrupt:
    print("Ctrl+C -> 정지")
finally:
    motors.stop()
    cap.release()
    cv2.destroyAllWindows()
    mqtt_client.loop_stop()
