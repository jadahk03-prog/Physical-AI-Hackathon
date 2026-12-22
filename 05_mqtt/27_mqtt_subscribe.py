# 27. MQTT 메시지 받기 (Subscriber)
# 같은 브로커 + 같은 토픽이어야 메시지를 받습니다. 종료: Ctrl+C
import paho.mqtt.client as mqtt
from mqtt_config import BROKER, PORT

TOPIC = "class/test"          # 보내는 쪽(26번)과 똑같이

def on_connect(client, userdata, flags, reason_code, properties):
    print(f"브로커 {BROKER} 연결:", reason_code)
    client.subscribe(TOPIC)   # 연결될 때마다 구독 (끊겼다 다시 붙어도 OK)

def on_message(client, userdata, msg):
    print(f"받음 [{msg.topic}] {msg.payload.decode()}")

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_message = on_message
client.connect(BROKER, PORT)

print("메시지를 기다리는 중...")
try:
    client.loop_forever()     # 계속 듣기
except KeyboardInterrupt:
    print("\n종료")
