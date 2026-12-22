# 05-6. 평행주차 동작만 따로 연습하기. 종료: Ctrl+C
# move_tank(각도, 왼쪽 속도, 오른쪽 속도): 바퀴가 그 각도만큼 돌면 스스로 멈춥니다.
# 실습: 1) 각도(70, 360)를 바꿔 기둥 사이에 쏙 들어가게 맞추세요.
#       2) 주차한 뒤 3초 기다렸다가 다시 나오는 leave_parking()을 완성하세요.
from HandsON_BuildHat_API import MotorPair
import time

drive = MotorPair('E', 'F')

TURN = 120    # 차 머리를 돌리는 각도
BACK = 420   # 뒤로 들어가는 거리(바퀴 각도)


def parking():
    drive.move_tank(TURN, -40, 40)      
    time.sleep(1)
    drive.move_tank(BACK, -40, -40)     
    time.sleep(1)
    drive.move_tank(-TURN, -40, 40)     


def leave_parking():
    # 코드를 작성하세요
    pass


print("Parking start")
try:
    parking()
    print("parked. wait 3s")
    time.sleep(3)
    leave_parking()
    drive.stop()

except KeyboardInterrupt:
    drive.stop()
    print("Motor stopped.")
