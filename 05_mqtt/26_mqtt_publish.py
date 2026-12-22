# 26. MQTT 메시지 보내기 (Publisher)
# 터미널에 글을 쓰고 Enter를 누르면 브로커로 보내집니다. 종료: Ctrl+C
import paho.mqtt.client as mqtt
from mqtt_config import BROKER, PORT, TEAM

TOPIC = "class/test"          # 받는 쪽(27번)과 똑같아야 합니다

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.connect(BROKER, PORT)
client.loop_start()           # 연결을 뒤에서 계속 유지
print(f"브로커 {BROKER} 연결. 토픽: {TOPIC}")

try:
    while True:
        data = input("보낼 메시지: ")
        message = f"{TEAM}: {data}"
        client.publish(TOPIC, message)
        print("보냄 ->", message)
except KeyboardInterrupt:
    print("\n종료")
finally:
    client.loop_stop()
    client.disconnect()
