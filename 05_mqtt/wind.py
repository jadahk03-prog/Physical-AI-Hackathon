# 풍차 스테이션 (6차시 MQTT 미션용, 풍차 장치에 연결된 라즈베리파이에서 실행)
# 29번과 같은 비밀번호 절차 + 통과하면 풍차 모터(F 포트)를 WIND_TIME초 돌린 뒤 GO를 보냅니다.
# 종료: Ctrl+C
import random
import time
import threading
import paho.mqtt.client as mqtt
from HandsON_BuildHat_API import Motor
from mqtt_config import BROKER, PORT, TEAM

WIND_SPEED = 50
WIND_TIME = 3

REQUEST_TOPIC = f"{TEAM}/request"
VERIFY_TOPIC = f"{TEAM}/verify"
RESULT_TOPIC = f"{TEAM}/result"

expected_message = f"{TEAM} connect"
current_password = None
motor = Motor('F')

def spin_then_go(client):
    print(f"풍차 회전 (속도 {WIND_SPEED}, {WIND_TIME}초)")
    motor.start(WIND_SPEED)
    time.sleep(WIND_TIME)
    motor.stop()
    client.publish(RESULT_TOPIC, "GO")
    print("GO 보냄 → 로봇 출발")

def on_connect(client, userdata, flags, reason_code, properties):
    client.subscribe([(REQUEST_TOPIC, 0), (VERIFY_TOPIC, 0)])
    print(f"[{TEAM}] 풍차 준비 완료. 연결 요청을 기다립니다...")

def on_message(client, userdata, msg):
    global current_password
    payload = msg.payload.decode().strip()
    if msg.topic == REQUEST_TOPIC:
        if payload != expected_message:
            print(f"거절: '{payload}' (형식은 '{expected_message}')")
            return
        current_password = ''.join(random.choices('0123456789', k=8))
        print(f"\n=== 비밀번호: {current_password} ===  ← 팀원에게 말로 알려 주세요\n")
    elif msg.topic == VERIFY_TOPIC:
        if current_password is not None and payload == current_password:
            print(f"통과! ({payload})")
            current_password = None
            # 모터를 도는 동안에도 MQTT가 멈추지 않도록 따로 실행
            threading.Thread(target=spin_then_go, args=(client,), daemon=True).start()
        else:
            print(f"틀림: {payload}")
            client.publish(RESULT_TOPIC, "FAIL")

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_message = on_message
client.connect(BROKER, PORT)
try:
    client.loop_forever()
except KeyboardInterrupt:
    motor.stop()
    print("\n종료")
