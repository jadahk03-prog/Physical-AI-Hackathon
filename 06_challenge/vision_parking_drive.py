#!/usr/bin/env python3
"""640x480 vision lane driving, blue finish detection, and two-pillar parking.

This is a standalone vision-only mission file. It does not load a PT model or
connect to MQTT. Tune the HSV ranges and timed parking values on the actual
track before driving.
"""

import time

import cv2
import numpy as np
from HandsON_BuildHat_API import DistanceSensor, MotorPair


# Camera and lane settings (pixel thresholds are for 640x480 processing).
CAMERA_INDEX = 0
FRAME_WIDTH, FRAME_HEIGHT = 640, 480
ROI_TOP, ROI_BOTTOM = 150, 470
YELLOW_LOWER = np.array([20, 80, 120], dtype=np.uint8)
YELLOW_UPPER = np.array([40, 255, 255], dtype=np.uint8)
INITIAL_LANE_WIDTH_PX = 260
MIN_LANE_WIDTH_PX = 140
MAX_LANE_WIDTH_PX = 460
WINDOW_COUNT = 9
WINDOW_MARGIN = 45
WINDOW_MIN_PIXELS = 18
LANE_EDGE_MARGIN_PX = 55

# Differential drive commands: values are motor power, not measured speed.
STRAIGHT_SPEED = 35
MIN_SPEED = 20
KP = 0.10
KD = 0.035
K_HEADING = 12.0
MAX_TURN = 28
CURVE_SLOW_GAIN = 18.0
ERROR_SLOW_GAIN = 0.025
TURN_SLOW_GAIN = 12.0
LEFT_TRIM = 0.0
RIGHT_TRIM = 0.0

# Blue finish patch detection. Uses a lower-center image region and requires
# several consecutive detections to avoid stopping on a brief blue object.
BLUE_LOWER = np.array([90, 80, 60], dtype=np.uint8)
BLUE_UPPER = np.array([135, 255, 255], dtype=np.uint8)
BLUE_ROI = (80, 220, 560, 475)  # x1, y1, x2, y2 in 640x480 image
BLUE_MIN_AREA = 3500
BLUE_CONFIRM_FRAMES = 3

# One distance sensor sees pillar 1, clears it, then sees pillar 2.
DISTANCE_PORT = "B"
PILLAR_NEAR_CM = 15
PILLAR_CLEAR_READS = 3

# Open-loop parking timings. Adjust at low motor power on the actual bay.
LEFT_MOTOR_PORT, RIGHT_MOTOR_PORT = "E", "F"
PARK_TURN_POWER = 25
PARK_TURN_SECONDS = 0.60
PARK_REVERSE_POWER = -25
PARK_REVERSE_SECONDS = 1.40
PARK_COUNTERTURN_SECONDS = 0.60
PARK_SETTLE_SECONDS = 0.50

SHOW_WINDOWS = False
LOG_INTERVAL_SECONDS = 0.5


def clamp(value, low, high):
    return max(low, min(high, value))


class VisionParkingDrive:
    def __init__(self):
        self.motors = MotorPair(LEFT_MOTOR_PORT, RIGHT_MOTOR_PORT)
        self.distance = DistanceSensor(DISTANCE_PORT)
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            raise RuntimeError("카메라를 열 수 없습니다. /dev/video0 연결을 확인하세요.")

        # Request MJPEG and 640x480. Some USB cameras ignore the request, so
        # read_frame also resizes the processing image to keep thresholds valid.
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"카메라 요청 {FRAME_WIDTH}x{FRAME_HEIGHT}, 드라이버 보고값 {actual_w}x{actual_h}")

        self.lane_width = float(INITIAL_LANE_WIDTH_PX)
        self.last_center_near = FRAME_WIDTH / 2
        self.previous_error = 0.0
        self.previous_time = None
        self.speed_command = float(MIN_SPEED)
        self.pillar_state = "WAIT_FIRST"
        self.clear_reads = 0
        self.blue_hits = 0
        self.last_log = 0.0
        self.frame_index = 0
        self.done = False

    def read_frame(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
        return cv2.flip(frame, 1)

    def detect_blue_finish(self, frame):
        x1, y1, x2, y2 = BLUE_ROI
        roi = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, BLUE_LOWER, BLUE_UPPER)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        largest = max((int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, count)), default=0)
        if largest >= BLUE_MIN_AREA:
            self.blue_hits += 1
        else:
            self.blue_hits = 0
        if SHOW_WINDOWS:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.imshow("Blue finish mask", mask)
        return self.blue_hits >= BLUE_CONFIRM_FRAMES, largest

    def lane_measurement(self, frame):
        roi = frame[ROI_TOP:ROI_BOTTOM, :]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        binary = (mask > 0).astype(np.uint8)
        nonzero_y, nonzero_x = binary.nonzero()
        # Keep only plausible lane pixels around the last estimated center.
        # This rejects yellow floor/edge markings outside the drivable lane.
        center_seed = self.last_center_near
        half_width = self.lane_width * 0.5
        x_grid = np.arange(FRAME_WIDTH)[None, :]
        lane_region = ((x_grid >= center_seed - half_width - LANE_EDGE_MARGIN_PX)
                       & (x_grid <= center_seed + half_width + LANE_EDGE_MARGIN_PX))
        binary = (binary & lane_region.astype(np.uint8)).astype(np.uint8)
        nonzero_y, nonzero_x = binary.nonzero()
        histogram = np.sum(binary[binary.shape[0] // 2:, :], axis=0)
        midpoint = int(clamp(center_seed, FRAME_WIDTH * 0.25, FRAME_WIDTH * 0.75))
        left_range = histogram[max(0, midpoint - int(MAX_LANE_WIDTH_PX)):midpoint]
        right_range = histogram[midpoint:min(FRAME_WIDTH, midpoint + int(MAX_LANE_WIDTH_PX))]
        left_base = (int(np.argmax(left_range) + max(0, midpoint - int(MAX_LANE_WIDTH_PX)))
                     if left_range.size else 0)
        right_offset = midpoint
        right_base = (int(np.argmax(right_range) + right_offset) if right_range.size else midpoint)
        left_current = left_base if histogram[left_base] >= WINDOW_MIN_PIXELS else None
        right_current = right_base if histogram[right_base] >= WINDOW_MIN_PIXELS else None
        if left_current is None and right_current is None:
            return None, 0.0, 0.0, mask, (None, None)

        left_ids, right_ids = [], []
        window_h = max(1, roi.shape[0] // WINDOW_COUNT)
        for window in range(WINDOW_COUNT):
            y_low = roi.shape[0] - (window + 1) * window_h
            y_high = roi.shape[0] - window * window_h
            for current, collected, side in (
                (left_current, left_ids, "left"), (right_current, right_ids, "right")
            ):
                if current is None:
                    continue
                inside = ((nonzero_y >= y_low) & (nonzero_y < y_high)
                          & (nonzero_x >= current - WINDOW_MARGIN)
                          & (nonzero_x < current + WINDOW_MARGIN))
                ids = np.flatnonzero(inside)
                collected.append(ids)
                if ids.size >= WINDOW_MIN_PIXELS:
                    new_current = int(np.mean(nonzero_x[ids]))
                    if side == "left":
                        left_current = new_current
                    else:
                        right_current = new_current

        def fit(groups):
            groups = [g for g in groups if g.size]
            if not groups:
                return None
            ids = np.concatenate(groups)
            if ids.size < WINDOW_MIN_PIXELS:
                return None
            return np.polyfit(nonzero_y[ids], nonzero_x[ids], 2)

        left_fit, right_fit = fit(left_ids), fit(right_ids)
        y_near = float(roi.shape[0] - 1)
        y_far = float(roi.shape[0] * 0.35)

        def xpos(coeff, y):
            return float(np.polyval(coeff, y))

        if left_fit is not None and right_fit is not None:
            left_near, right_near = xpos(left_fit, y_near), xpos(right_fit, y_near)
            measured = right_near - left_near
            if MIN_LANE_WIDTH_PX <= measured <= MAX_LANE_WIDTH_PX:
                self.lane_width = 0.8 * self.lane_width + 0.2 * measured
            else:
                # Two unrelated yellow regions are not a lane pair.
                if abs(left_near - center_seed) < abs(right_near - center_seed):
                    right_fit = None
                else:
                    left_fit = None
        if left_fit is not None and right_fit is not None:
            center_near = (left_near + right_near) / 2
            center_far = (xpos(left_fit, y_far) + xpos(right_fit, y_far)) / 2
            center_quarter = (xpos(left_fit, roi.shape[0] * 0.25)
                              + xpos(right_fit, roi.shape[0] * 0.25)) / 2
        elif left_fit is not None:
            center_near = xpos(left_fit, y_near) + self.lane_width / 2
            center_far = xpos(left_fit, y_far) + self.lane_width / 2
            center_quarter = xpos(left_fit, roi.shape[0] * 0.25) + self.lane_width / 2
        elif right_fit is not None:
            center_near = xpos(right_fit, y_near) - self.lane_width / 2
            center_far = xpos(right_fit, y_far) - self.lane_width / 2
            center_quarter = xpos(right_fit, roi.shape[0] * 0.25) - self.lane_width / 2
        else:
            return None, 0.0, 0.0, mask, (None, None)

        self.last_center_near = center_near
        error = center_near - FRAME_WIDTH / 2
        heading = (center_near - center_far) / max(1.0, y_near - y_far)
        curve = abs(center_near - 2 * center_far + center_quarter) / FRAME_WIDTH
        return error, heading, curve, mask, (left_fit, right_fit)

    def update_pillar_sequence(self):
        cm = self.distance.get_distance_cm()
        near = cm != -1 and 0 < cm < PILLAR_NEAR_CM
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

    def drive_lane(self, frame):
        error, heading, curve, mask, fits = self.lane_measurement(frame)
        if error is None:
            self.motors.stop()
            print("차선을 못 찾음: 안전 정지")
            return
        now = time.monotonic()
        dt = 0.05 if self.previous_time is None else clamp(now - self.previous_time, 0.01, 0.20)
        derivative = (error - self.previous_error) / dt
        self.previous_error, self.previous_time = error, now
        turn = clamp(KP * error + KD * derivative * 0.05 + K_HEADING * heading,
                     -MAX_TURN, MAX_TURN)
        speed_drop = (ERROR_SLOW_GAIN * abs(error) + CURVE_SLOW_GAIN * curve
                      + TURN_SLOW_GAIN * abs(turn) / MAX_TURN)
        desired = clamp(STRAIGHT_SPEED - speed_drop, MIN_SPEED, STRAIGHT_SPEED)
        self.speed_command += clamp(desired - self.speed_command, -4.0, 1.5)
        turn = clamp(turn, -self.speed_command * 0.65, self.speed_command * 0.65)
        left = int(clamp(self.speed_command + turn + LEFT_TRIM, 0, 100))
        right = int(clamp(self.speed_command - turn + RIGHT_TRIM, 0, 100))
        self.motors.start_tank(left, right)

        if now - self.last_log >= LOG_INTERVAL_SECONDS:
            print(f"차선 오차={error:.0f}px, 조향={turn:.1f}, 속도명령={self.speed_command:.0f}, L/R={left}/{right}")
            self.last_log = now
        if SHOW_WINDOWS:
            view = frame.copy()
            cv2.rectangle(view, (0, ROI_TOP), (FRAME_WIDTH - 1, ROI_BOTTOM), (0, 255, 0), 2)
            cv2.putText(view, f"err={error:.0f} speed={self.speed_command:.0f}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            cv2.imshow("Vision lane drive", view)
            cv2.imshow("Yellow lane mask", mask)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                self.done = True

    def parking_maneuver(self):
        self.motors.stop()
        time.sleep(PARK_SETTLE_SECONDS)
        # Timed differential turns are open-loop: tune duration, power, and
        # direction for the actual car and parking bay at low speed.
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
        print("640x480 비전 주행 시작. 파란 영역이면 종료, 두 번째 기둥이면 주차합니다. Ctrl+C 종료")
        while not self.done:
            frame = self.read_frame()
            if frame is None:
                self.motors.stop()
                print("카메라 프레임 수신 실패: 정지")
                time.sleep(0.1)
                continue
            self.frame_index += 1

            blue, blue_area = self.detect_blue_finish(frame)
            if blue:
                self.motors.stop()
                print(f"파란색 종료 영역 확인 (area={blue_area}px): 주행 종료")
                self.done = True
                break

            if self.update_pillar_sequence():
                self.parking_maneuver()
                self.done = True
                break

            self.drive_lane(frame)
            if SHOW_WINDOWS and cv2.waitKey(1) & 0xFF == ord("q"):
                self.done = True

    def close(self):
        try:
            self.motors.stop()
        finally:
            self.cap.release()
            if SHOW_WINDOWS:
                cv2.destroyAllWindows()


def main():
    car = None
    try:
        car = VisionParkingDrive()
        car.run()
    except KeyboardInterrupt:
        print("사용자 중단")
    finally:
        if car is not None:
            car.close()


if __name__ == "__main__":
    main()
