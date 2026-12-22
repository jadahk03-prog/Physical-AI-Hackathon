# 05-5. 직진하며 기둥 두 개를 차례로 인식하고, 두 번째 기둥에서 정지하기. 종료: Ctrl+C
# 기둥에는 두께가 있어서, 첫 번째 기둥을 "다 지나갔는지" 확인하는 단계가 필요합니다.
#   1번 기둥 보임 -> 1번 기둥 지나감(안 보임) -> 2번 기둥 보임 -> 정지
from HandsON_BuildHat_API import MotorPair, DistanceSensor
import time

drive = MotorPair('E', 'F')
distance = DistanceSensor('B')

SPEED = 30       # 직진 속도
PILLAR_CM = 15   # 이 거리(cm)보다 가까우면 "기둥이 있다"


def pillar_near():
    """기둥이 옆에 있으면 True"""
    dis = distance.get_distance_cm()
    return dis != -1 and dis < PILLAR_CM


print("Find two pillars...")
try:
    drive.start_tank(SPEED, SPEED)     # 직진 시작

    while not pillar_near():           # 1번 기둥이 보일 때까지
        time.sleep(0.01)
    print("first detected")

    while pillar_near():               # 1번 기둥을 다 지나갈 때까지
        time.sleep(0.01)
    print("passed")

    while not pillar_near():           # 2번 기둥이 보일 때까지
        time.sleep(0.01)
    drive.stop()
    print("second detected!")

except KeyboardInterrupt:
    drive.stop()
    print("Motor stopped.")
