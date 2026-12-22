# 06. 통합 미션 (슬라이드: 통합 미션)
# 지금까지 만든 기능을 이어 붙여 코스를 완주하세요.
#   1. 출발해서 직진
#   2. 기둥 두 개 인식            -> 05_motor_pair5 참고
#   3. 기둥 사이에 주차, 3초 뒤 출차 -> 05_motor_pair6 참고
#   4. 다시 직진하다가 빨강 라인에서 정지 -> 05_motor_pair3 참고
# 종료: Ctrl+C
from HandsON_BuildHat_API import MotorPair, ColorSensor, DistanceSensor
import time

drive = MotorPair('E', 'F')
color = ColorSensor('A')
distance = DistanceSensor('B')

SPEED = 30       # 직진 속도
PILLAR_CM = 15   # 기둥 인식 거리(cm)
TURN = 70        # 주차 회전 각도
BACK = 360       # 주차 후진 거리


def go():
    drive.start_tank(SPEED, SPEED)


def pillar_near():
    dis = distance.get_distance_cm()
    return dis != -1 and dis < PILLAR_CM


def parking():
    drive.move_tank(TURN, -25, 25)
    time.sleep(1)
    drive.move_tank(BACK, -25, -25)
    time.sleep(1)
    drive.move_tank(-TURN, -25, 25)


def leave_parking():
    # 05_motor_pair6에서 완성한 코드를 넣으세요
    pass


try:
    go()

    # 1번 기둥 인식 -> 1번 기둥 지나가기 -> 2번 기둥 인식 후 정지

    # 주차 -> 3초 기다리기 -> 출차

    # 다시 직진 -> 빨강 라인에서 정지

    drive.stop()
    print("Mission complete!")

except KeyboardInterrupt:
    drive.stop()
    print("Motor stopped.")
