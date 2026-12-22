#!/usr/bin/env python3
"""Integrated Raspberry Pi mini-car challenge controller.

Combines the repository's camera lane following, optional red-line stop,
YOLO stop-sign handling, ArUco windmill checkpoint, MQTT handshake, and
two-pillar-triggered scripted parking maneuver.

Copy this file into ~/Desktop/06_challenge on the Pi. Hardware-dependent
settings at the top must be calibrated on the actual track before driving.
"""

import os
import threading
import time

import cv2
import numpy as np
import paho.mqtt.client as mqtt
from HandsON_BuildHat_API import ColorSensor, DistanceSensor, MotorPair
from mqtt_config import BROKER, PORT, TEAM
from ultralytics import YOLO


# ------------------------------ Settings ------------------------------
CAMERA_INDEX = 0
FRAME_WIDTH, FRAME_HEIGHT = 640, 480
ROI_TOP, ROI_BOTTOM = 270, 450
YELLOW_LOWER = np.array([20, 80, 120], dtype=np.uint8)
YELLOW_UPPER = np.array([40, 255, 255], dtype=np.uint8)
INITIAL_LANE_WIDTH_PX = 380

STRAIGHT_SPEED = 35             # motor command on a straight, 0..100
MIN_DRIVE_SPEED = 20            # reduced command in a sharp turn
MAX_DRIVE_SPEED = 45            # hard software ceiling
KP = 0.10                       # lateral pixel error -> differential motor command
KD = 0.035                      # damp fast side-to-side corrections
K_HEADING = 12.0                # fitted lane direction -> differential command
MAX_TURN = 28
WINDOW_COUNT = 9
WINDOW_MARGIN = 45
WINDOW_MIN_PIXELS = 18
CURVE_SLOW_GAIN = 18.0
ERROR_SLOW_GAIN = 0.025
TURN_SLOW_GAIN = 12.0           # extra speed reduction at full steering demand
SPEED_UP_RATE = 30.0             # output units/second; smooth acceleration
SPEED_DOWN_RATE = 70.0           # brake response is quicker than acceleration
LEFT_MOTOR_SCALE = 1.00         # calibrate independently if one motor is weaker
RIGHT_MOTOR_SCALE = 1.00
LEFT_MOTOR_TRIM = 0.0           # additive correction for straight-line drift
RIGHT_MOTOR_TRIM = 0.0
CONTROL_LOG_INTERVAL = 0.5      # telemetry in the SSH terminal; no video window needed
SHOW_LOCAL_WINDOW = False  # Leave False for headless/SSH operation.

ENABLE_PILLAR_PARKING = True
DISTANCE_PORT = "B"
PILLAR_DETECT_CM = 15
PILLAR_CLEAR_READS = 3

ENABLE_RED_LINE_STOP = False  # Enable only if the color sensor faces the track.
COLOR_PORT = "A"

MODEL_CANDIDATES = ("best.pt", "best(sample).pt")
STOP_LABEL = "stop-sign"
SIGN_CONFIDENCE = 0.5
SIGN_IMAGE_SIZE = 320
SIGN_CHECK_EVERY_N_FRAMES = 3
SIGN_APPROACH_WIDTH_PX = 120
STOP_WAIT_SECONDS = 3
SIGN_COOLDOWN_SECONDS = 4

ENABLE_ARUCO_MQTT = True
ARUCO_TARGET_ID = 1
ARUCO_DICTIONARY = cv2.aruco.DICT_4X4_50
ARUCO_APPROACH_WIDTH_PX = 80

LEFT_MOTOR_PORT, RIGHT_MOTOR_PORT = "E", "F"

# Existing hand-tuned maneuver from the challenge script. Calibrate these
# on the real parking bay at low speed before running autonomously.
PARK_TURN_DEGREES = 70
PARK_TURN_SPEED = 25
PARK_REVERSE_DEGREES = 360
PARK_REVERSE_SPEED = -25
PARK_SETTLE_SECONDS = 1.0
PARK_EXIT_FORWARD_DEGREES = 0  # Set >0 only if the track requires a short exit move.


def clamp(value, low, high):
    return max(low, min(high, value))


class MiniCarMission:
    def __init__(self):
        self.motors = MotorPair(LEFT_MOTOR_PORT, RIGHT_MOTOR_PORT)
        self.distance = DistanceSensor(DISTANCE_PORT) if ENABLE_PILLAR_PARKING else None
        self.color = ColorSensor(COLOR_PORT) if ENABLE_RED_LINE_STOP else None

        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            raise RuntimeError("카메라를 열 수 없습니다. /dev/video0과 연결 상태를 확인하세요.")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.lane_width = INITIAL_LANE_WIDTH_PX
        self.previous_lane_error = 0.0
        self.previous_control_time = None
        self.current_speed_command = float(MIN_DRIVE_SPEED)
        self.last_control_log = 0.0
        self.frame_count = 0
        self.last_sign_check = 0.0
        self.sign_ignore_until = 0.0
        self.pillar_state = "WAIT_FIRST"
        self.pillar_clear_count = 0
        self.windmill_done = False
        self.finished = False

        self.model = self._load_model()
        self.aruco = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(ARUCO_DICTIONARY),
            cv2.aruco.DetectorParameters(),
        )

        self.mqtt_client = None
        self.mqtt_result = None
        self.mqtt_event = threading.Event()
        if ENABLE_ARUCO_MQTT:
            self._start_mqtt()

    @staticmethod
    def _load_model():
        here = os.path.dirname(os.path.abspath(__file__))
        for filename in MODEL_CANDIDATES:
            path = os.path.join(here, filename)
            if os.path.isfile(path):
                print(f"YOLO 모델: {path}")
                return YOLO(path, task="detect")
        raise FileNotFoundError(
            "YOLO 모델을 찾지 못했습니다. 06_challenge에 best.pt 또는 "
            "best(sample).pt를 복사하세요."
        )

    def _start_mqtt(self):
        self.request_topic = f"{TEAM}/request"
        self.verify_topic = f"{TEAM}/verify"
        self.result_topic = f"{TEAM}/result"
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        client.on_connect = self._mqtt_connected
        client.on_message = self._mqtt_message
        client.connect(BROKER, PORT, keepalive=30)
        client.loop_start()
        self.mqtt_client = client

    def _mqtt_connected(self, client, userdata, flags, reason_code, properties):
        client.subscribe(self.result_topic)
        print(f"MQTT 연결: {BROKER}:{PORT}, team={TEAM}")

    def _mqtt_message(self, client, userdata, message):
        self.mqtt_result = message.payload.decode(errors="replace").strip()
        self.mqtt_event.set()

    def read_frame(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        return cv2.flip(frame, 1)

    def lane_error(self, frame):
        """Find lane boundaries with a bottom-up sliding-window search.

        HSV thresholds intentionally remain the existing project values. The
        controller can be tuned independently before camera color calibration.
        Returns lateral error, heading slope, curvature proxy, mask, points,
        and ROI vertical bounds.
        """
        height, width = frame.shape[:2]
        top = clamp(ROI_TOP, 0, height - 1)
        bottom = clamp(ROI_BOTTOM, top + 1, height)
        roi = frame[top:bottom, :]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER)
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8)
        )
        binary = (mask > 0).astype(np.uint8)
        histogram = np.sum(binary[roi.shape[0] // 2:, :], axis=0)
        midpoint = width // 2
        left_base = int(np.argmax(histogram[:midpoint])) if midpoint else None
        right_base = (int(np.argmax(histogram[midpoint:]) + midpoint)
                      if midpoint < width else None)
        if (left_base is None or histogram[left_base] < WINDOW_MIN_PIXELS
                or histogram[right_base] < WINDOW_MIN_PIXELS):
            # Keep a single visible boundary when the other side is occluded.
            peaks = np.flatnonzero(histogram >= WINDOW_MIN_PIXELS)
            if len(peaks) == 0:
                return None, 0.0, 0.0, mask, (None, None), top, bottom
            peak = int(peaks[np.argmax(histogram[peaks])])
            if peak < midpoint:
                left_base, right_base = peak, None
            else:
                left_base, right_base = None, peak

        nonzero_y, nonzero_x = binary.nonzero()
        window_height = max(1, roi.shape[0] // WINDOW_COUNT)
        left_current, right_current = left_base, right_base
        left_indices, right_indices = [], []
        for window in range(WINDOW_COUNT):
            y_low = roi.shape[0] - (window + 1) * window_height
            y_high = roi.shape[0] - window * window_height
            if left_current is not None:
                in_left = ((nonzero_y >= y_low) & (nonzero_y < y_high)
                           & (nonzero_x >= left_current - WINDOW_MARGIN)
                           & (nonzero_x < left_current + WINDOW_MARGIN))
                ids = np.flatnonzero(in_left)
                left_indices.append(ids)
                if ids.size >= WINDOW_MIN_PIXELS:
                    left_current = int(np.mean(nonzero_x[ids]))
            if right_current is not None:
                in_right = ((nonzero_y >= y_low) & (nonzero_y < y_high)
                            & (nonzero_x >= right_current - WINDOW_MARGIN)
                            & (nonzero_x < right_current + WINDOW_MARGIN))
                ids = np.flatnonzero(in_right)
                right_indices.append(ids)
                if ids.size >= WINDOW_MIN_PIXELS:
                    right_current = int(np.mean(nonzero_x[ids]))

        def fit(indices):
            if not indices:
                return None
            selected = np.concatenate(indices)
            if selected.size < WINDOW_MIN_PIXELS:
                return None
            return np.polyfit(nonzero_y[selected], nonzero_x[selected], 2)

        left_fit, right_fit = fit(left_indices), fit(right_indices)
        y_near = float(roi.shape[0] - 1)
        y_far = float(roi.shape[0] * 0.35)
        y_mid = (y_near + y_far) * 0.5

        def x_at(coeff, y):
            return float(np.polyval(coeff, y))

        if left_fit is not None and right_fit is not None:
            left_near, right_near = x_at(left_fit, y_near), x_at(right_fit, y_near)
            measured_width = right_near - left_near
            if 0.35 * width <= measured_width <= 0.98 * width:
                self.lane_width = 0.8 * self.lane_width + 0.2 * measured_width
            center_near = (left_near + right_near) * 0.5
            center_far = (x_at(left_fit, y_far) + x_at(right_fit, y_far)) * 0.5
        elif left_fit is not None:
            center_near = x_at(left_fit, y_near) + self.lane_width * 0.5
            center_far = x_at(left_fit, y_far) + self.lane_width * 0.5
        elif right_fit is not None:
            center_near = x_at(right_fit, y_near) - self.lane_width * 0.5
            center_far = x_at(right_fit, y_far) - self.lane_width * 0.5
        else:
            return None, 0.0, 0.0, mask, (None, None), top, bottom

        lateral_error = center_near - width * 0.5
        dy = max(1.0, y_near - y_far)
        heading_slope = (center_near - center_far) / dy
        # Difference in local lane direction over the ROI is a curvature proxy.
        y_quarter = roi.shape[0] * 0.25
        center_quarter = (
            (x_at(left_fit, y_quarter) + x_at(right_fit, y_quarter)) * 0.5
            if left_fit is not None and right_fit is not None else
            x_at(left_fit, y_quarter) + self.lane_width * 0.5
            if left_fit is not None else
            x_at(right_fit, y_quarter) - self.lane_width * 0.5
        )
        curvature_proxy = abs(center_near - 2.0 * center_far + center_quarter) / max(1.0, width)
        boundary_points = (left_fit, right_fit)
        return lateral_error, heading_slope, curvature_proxy, mask, boundary_points, top, bottom

    def update_pillar_parking_trigger(self):
        """Sequence: detect pillar 1, pass it, detect pillar 2, then park."""
        if self.distance is None:
            return False
        cm = self.distance.get_distance_cm()
        near = cm != -1 and 0 < cm < PILLAR_DETECT_CM
        if self.pillar_state == "WAIT_FIRST":
            if near:
                self.pillar_state = "PASS_FIRST"
                self.pillar_clear_count = 0
                print(f"첫 번째 기둥 감지 ({cm:.1f} cm): 통과 중")
        elif self.pillar_state == "PASS_FIRST":
            if near:
                self.pillar_clear_count = 0
            else:
                self.pillar_clear_count += 1
                if self.pillar_clear_count >= PILLAR_CLEAR_READS:
                    self.pillar_state = "WAIT_SECOND"
                    print("첫 번째 기둥 통과. 두 번째 기둥 대기")
        elif self.pillar_state == "WAIT_SECOND" and near:
            self.pillar_state = "PARK"
            print(f"두 번째 기둥 감지 ({cm:.1f} cm): 주차 시나리오 시작")
            return True
        return False

    def red_line_detected(self):
        return self.color is not None and str(self.color.get_color()).lower() == "red"

    def detect_sign(self, frame):
        if self.model is None:
            return None
        now = time.monotonic()
        if now < self.sign_ignore_until or self.frame_count % SIGN_CHECK_EVERY_N_FRAMES:
            return None
        results = self.model(
            frame, conf=SIGN_CONFIDENCE, imgsz=SIGN_IMAGE_SIZE, verbose=False
        )
        candidates = []
        for box in results[0].boxes:
            class_id = int(box.cls.item())
            label = str(self.model.names[class_id]).strip().lower()
            xywh = box.xywh[0].tolist()
            width = int(xywh[2])
            if width >= SIGN_APPROACH_WIDTH_PX:
                candidates.append((float(box.conf.item()), label))
        if not candidates:
            return None
        return max(candidates)[1]

    def target_marker_visible(self, frame):
        if not ENABLE_ARUCO_MQTT or self.windmill_done:
            return False
        corners, ids, _ = self.aruco.detectMarkers(frame)
        if ids is None:
            return False
        for marker_corners, marker_id in zip(corners, ids.flatten()):
            if int(marker_id) != ARUCO_TARGET_ID:
                continue
            points = marker_corners[0]
            if float(points[:, 0].max() - points[:, 0].min()) >= ARUCO_APPROACH_WIDTH_PX:
                return True
        return False

    def set_lane_drive(self, frame, show=False):
        error, heading, curvature, mask, fits, top, bottom = self.lane_error(frame)
        if error is None:
            self.motors.stop()
            print("차선 미검출: 정지")
            return False
        now = time.monotonic()
        dt = (0.05 if self.previous_control_time is None else
              clamp(now - self.previous_control_time, 0.01, 0.20))
        delta_error = error - self.previous_lane_error
        self.previous_lane_error = error
        self.previous_control_time = now

        turn = int(clamp(KP * error + KD * delta_error + K_HEADING * heading,
                         -MAX_TURN, MAX_TURN))
        width = frame.shape[1]
        turn_ratio = min(1.0, abs(turn) / max(1.0, MAX_TURN))
        speed_drop = (ERROR_SLOW_GAIN * abs(error)
                      + CURVE_SLOW_GAIN * curvature
                      + TURN_SLOW_GAIN * turn_ratio)
        desired_speed = clamp(STRAIGHT_SPEED - speed_drop,
                              MIN_DRIVE_SPEED, MAX_DRIVE_SPEED)
        speed_delta = clamp(desired_speed - self.current_speed_command,
                            -SPEED_DOWN_RATE * dt, SPEED_UP_RATE * dt)
        self.current_speed_command += speed_delta
        target_speed = int(round(self.current_speed_command))
        # Keep both wheels forward. The inner wheel slows as steering demand
        # grows; the outer wheel speeds up. Per-motor scale/trim handles build
        # differences that the steering feedback alone cannot remove.
        turn_limit = min(MAX_TURN, target_speed * 0.65)
        turn = clamp(turn, -turn_limit, turn_limit)
        left_raw = target_speed + turn + LEFT_MOTOR_TRIM
        right_raw = target_speed - turn + RIGHT_MOTOR_TRIM
        left = int(clamp(left_raw * LEFT_MOTOR_SCALE, 0, 100))
        right = int(clamp(right_raw * RIGHT_MOTOR_SCALE, 0, 100))
        self.motors.start_tank(left, right)
        if now - self.last_control_log >= CONTROL_LOG_INTERVAL:
            print(f"lane err={error:.0f}px turn={turn:.1f} speed={target_speed} L={left} R={right}")
            self.last_control_log = now
        if show:
            view = frame.copy()
            cv2.rectangle(view, (0, top), (view.shape[1] - 1, bottom), (0, 255, 0), 2)
            cv2.putText(view, f"v={target_speed} L={left} R={right} err={error:.0f}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("Mini-car lane", view)
            cv2.imshow("Lane mask", mask)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                self.finished = True
                return False
        return True

    def parking_maneuver(self):
        self.motors.stop()
        print("주차 동작 시작")
        # Three calibrated encoder moves: angle the rear, reverse into the bay,
        # then counter-steer to align. Keep all speeds low during calibration.
        self.motors.move_tank(PARK_TURN_DEGREES, -PARK_TURN_SPEED, PARK_TURN_SPEED)
        time.sleep(PARK_SETTLE_SECONDS)
        self.motors.move_tank(
            PARK_REVERSE_DEGREES, PARK_REVERSE_SPEED, PARK_REVERSE_SPEED
        )
        time.sleep(PARK_SETTLE_SECONDS)
        self.motors.move_tank(-PARK_TURN_DEGREES, -PARK_TURN_SPEED, PARK_TURN_SPEED)
        if PARK_EXIT_FORWARD_DEGREES > 0:
            self.motors.move_tank(PARK_EXIT_FORWARD_DEGREES,
                                  PARK_TURN_SPEED, PARK_TURN_SPEED)
        self.motors.stop()
        print("주차 완료")

    def mqtt_handshake(self):
        self.motors.stop()
        expected = f"{TEAM} connect"
        while True:
            entered = input(f"연결 메시지를 입력하세요 ({expected}): ").strip()
            if entered == expected:
                self.mqtt_client.publish(self.request_topic, entered)
                break
            print("메시지 형식이 맞지 않습니다.")

        while True:
            password = input("팀원에게 받은 비밀번호: ").strip()
            self.mqtt_result = None
            self.mqtt_event.clear()
            self.mqtt_client.publish(self.verify_topic, password)
            if not self.mqtt_event.wait(timeout=15):
                print("응답이 없습니다. MQTT 연결과 팀원 프로그램을 확인하세요.")
                continue
            if self.mqtt_result == "GO":
                print("풍차 미션 통과")
                self.windmill_done = True
                return
            print("비밀번호가 맞지 않습니다. 다시 입력하세요.")

    def run(self):
        print("미션 주행 시작: Ctrl+C 또는 카메라 창에서 q로 종료")
        while not self.finished:
            frame = self.read_frame()
            if frame is None:
                self.motors.stop()
                print("카메라 프레임 수신 실패: 정지")
                time.sleep(0.1)
                continue
            self.frame_count += 1

            # The distance sensor is used as a two-pillar parking trigger.
            # It must not treat the first pillar as a generic obstacle stop,
            # or the robot could never pass it and see the second one.
            if self.update_pillar_parking_trigger():
                self.parking_maneuver()
                self.finished = True
                break

            if not self.set_lane_drive(frame, SHOW_LOCAL_WINDOW):
                continue

            if self.red_line_detected():
                self.motors.stop()
                print("빨간 정지선 감지: 미션 종료")
                self.finished = True
                break

            if self.target_marker_visible(frame):
                self.mqtt_handshake()
                continue

            sign = self.detect_sign(frame)
            if sign == STOP_LABEL:
                self.motors.stop()
                print(f"정지 표지판: {STOP_WAIT_SECONDS}초 정차")
                time.sleep(STOP_WAIT_SECONDS)
                self.sign_ignore_until = time.monotonic() + SIGN_COOLDOWN_SECONDS

    def close(self):
        try:
            self.motors.stop()
        finally:
            self.cap.release()
            if SHOW_LOCAL_WINDOW:
                cv2.destroyAllWindows()
            if self.mqtt_client is not None:
                self.mqtt_client.loop_stop()
                self.mqtt_client.disconnect()


def main():
    mission = None
    try:
        mission = MiniCarMission()
        mission.run()
    except KeyboardInterrupt:
        print("사용자 중단: 모터 정지")
    finally:
        if mission is not None:
            mission.close()


if __name__ == "__main__":
    main()
