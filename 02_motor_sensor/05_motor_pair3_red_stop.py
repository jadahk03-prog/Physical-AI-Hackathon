# 05-3. 직진하다가 파랑 라인에서 정지하기. 종료: Ctrl+C
# 컬러센서는 바닥을 보고, get_color()로 지금 밟고 있는 색의 이름을 알려 줍니다.
from HandsON_BuildHat_API import MotorPair, ColorSensor
import time

drive = MotorPair('E', 'F')
color = ColorSensor('A')

SPEED = 30     # 직진 속도

print("Go straight until blue...")
try:
    drive.start_tank(SPEED, SPEED)       # 직진 시작

    while True:
        col = color.get_color()          # 바닥 색 읽기
        print(col)
        if col == 'blue':                # 파랑이면
            drive.stop()                 # 멈추고
            print("blue line detected!")
            break                        # 반복 끝
        time.sleep(0.01)

except KeyboardInterrupt:
    drive.stop()
    print("Motor stopped.")
