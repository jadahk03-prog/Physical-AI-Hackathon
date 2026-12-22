# 05-1. 모터 두 개로 움직이기 (start_tank / move_tank)
# 실습: 코드를 바꿔 "전진 후 돌아서 제자리로 복귀하기"를 완성하세요.
# 끄기: 실행 창을 클릭하고 Ctrl+C (창을 X로 닫으면 모터가 멈추지 않습니다)
from HandsON_BuildHat_API import MotorPair
import time

drive = MotorPair('E', 'F')

try:
    print("Start_tank Spin left...")
    drive.start_tank(40, 40)        #왼쪽모터 출력40, 오른쪽 모터 출력 40
    time.sleep(1.5)

    drive.stop()
    time.sleep(0.5)

    print("Move_tank Spin right...")
    drive.move_tank(360, 40, -40)    # 바퀴가 360도 돌면 스스로 멈춤
    time.sleep(1.5)
    print("Done.")

except KeyboardInterrupt:            # Ctrl+C를 누르면
    print("Ctrl+C -> 정지")
finally:                             # 끝나거나 Ctrl+C로 멈출 때 꼭 실행
    drive.stop()
