# 29. 비밀번호 발급 스테이션 (팀원 B가 실행)
# A 로봇이 "team01 connect"를 보내면 8자리 비밀번호를 만들어 화면에 보여 줍니다.
# B는 비밀번호를 A에게 "말로" 알려 주고, A가 맞게 보내면 GO를 보냅니다. 종료: Ctrl+C
import random
import paho.mqtt.client as mqtt
from mqtt_config import BROKER, PORT, TEAM

REQUEST_TOPIC = f"{TEAM}/request"     # A → B : "team01 connect"
VERIFY_TOPIC = f"{TEAM}/verify"       # A → B : 들은 비밀번호
RESULT_TOPIC = f"{TEAM}/result"       # B → A : "GO" 또는 "FAIL"

expected_message = f"{TEAM} connect"
current_password = None

def on_connect(client, userdata, flags, reason_code, properties):
    client.subscribe([(REQUEST_TOPIC, 0), (VERIFY_TOPIC, 0)])
    print(f"[{TEAM}] 비밀번호 스테이션 준비 완료. 연결 요청을 기다립니다...")

def on_message(client, userdata, msg):
    global current_password
    payload = msg.payload.decode().strip()

    if msg.topic == REQUEST_TOPIC:
        if payload != expected_message:
            print(f"거절: '{payload}' (형식은 '{expected_message}')")
            return
        current_password = ''.join(random.choices('0123456789', k=8))
        print(f"\n요청 받음: {payload}")
        print(f"=== 비밀번호: {current_password} ===  ← 팀원에게 말로 알려 주세요\n")

    elif msg.topic == VERIFY_TOPIC:
        if current_password is not None and payload == current_password:
            print(f"통과! ({payload})  A 로봇 출발")
            client.publish(RESULT_TOPIC, "GO")
            current_password = None
        else:
            print(f"틀림: {payload}  (다시 시도)")
            client.publish(RESULT_TOPIC, "FAIL")

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_message = on_message
client.connect(BROKER, PORT)
try:
    client.loop_forever()
except KeyboardInterrupt:
    print("\n종료")
