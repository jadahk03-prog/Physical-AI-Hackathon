# 05-2. 똑바로 직진하기. 종료: Ctrl+C
# start_tank(왼쪽, 오른쪽)에 같은 속도를 주면 직진합니다.
# 실습: 로봇이 한쪽으로 휘면 LEFT 또는 RIGHT 값을 조금씩 바꿔 똑바로 가게 맞춰 보세요.
from HandsON_BuildHat_API import MotorPair
import time

drive = MotorPair('E', 'F')

LEFT = 50     # 왼쪽 바퀴 속도
RIGHT = 50    # 오른쪽 바퀴 속도
TIME = 10      # 몇 초 동안 달릴지

print("Go straight...")
try:
    drive.start_tank(LEFT, RIGHT)    # 출발
    time.sleep(TIME)                 # TIME초 동안 계속 달림
    drive.stop()                     # 정지
    print("Done.")

except KeyboardInterrupt:
    drive.stop()
    print("Motor stopped.")
