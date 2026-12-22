# 05-4. 직진하다가 거리센서로 물체를 감지하면 정지하기. 종료: Ctrl+C
# 거리센서는 앞에서 오른쪽을 보게 달려 있습니다.
# 아무것도 없으면 거리가 -1로 나오므로 dis != -1 조건이 꼭 필요합니다.
from HandsON_BuildHat_API import MotorPair, DistanceSensor
import time

drive = MotorPair('E', 'F')
distance = DistanceSensor('B')

SPEED = 30      # 직진 속도
STOP_CM = 15    # 이 거리(cm)보다 가까우면 정지

print("Go straight until object...")
try:
    drive.start_tank(SPEED, SPEED)           # 직진 시작

    while True:
        dis = distance.get_distance_cm()     # 거리 읽기 (없으면 -1)
        print(dis)
        if dis != -1 and dis < STOP_CM:      # 물체가 가까이 있으면
            drive.stop()
            print("Object detected!")
            break
        time.sleep(0.01)

except KeyboardInterrupt:
    drive.stop()
    print("Motor stopped.")
