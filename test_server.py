import os
os.environ["EVENTLET_NO_GREENDNS"] = "yes"

import eventlet
import socketio
import flask

# Khởi tạo server
sio = socketio.Server(
    async_mode="eventlet",
    cors_allowed_origins="*",
    logger=True,
    engineio_logger=True
)
app = flask.Flask(__name__)
application = socketio.WSGIApp(sio, app)


# ---- Handlers ----
@sio.on("connect", namespace="/")
@sio.on("connect", namespace="")
def connect(sid, environ):
    print("✅ Simulator connected!", sid)

@sio.on("disconnect", namespace="/")
@sio.on("disconnect", namespace="")
def disconnect(sid):
    print("❌ Simulator disconnected!", sid)

@sio.on("telemetry", namespace="/")
@sio.on("telemetry", namespace="")
def telemetry(sid, data):
    print("🔥 Telemetry event nhận được!")
    print(f"Steering: {data['steering_angle']}, Speed: {data['speed']}")
    print(f"Image length: {len(data['image'])}")


@sio.on("*", namespace="/")
@sio.on("*", namespace="")
def catch_all(event, sid, data=None):
    print(f"📡 Event khác: {event}, sid={sid}, data type={type(data)}")


# ---- Main ----
if __name__ == "__main__":
    print("🚀 Test server running on port 4567 ...")
    eventlet.wsgi.server(eventlet.listen(("", 4567)), application)
