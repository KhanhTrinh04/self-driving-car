import os, json
os.environ["EVENTLET_NO_GREENDNS"] = "yes"  # tránh lỗi MutableMapping

import base64
from io import BytesIO
import numpy as np
from PIL import Image
import eventlet
import eventlet.wsgi
import socketio
import flask
from keras.models import load_model
import utils
from model import Normalize  # chỉ import class, không train

# ==============================
# CONFIG
# ==============================
MODEL_PATH = r"models/model.h5"
MAX_SPEED = 25
MIN_SPEED = 10
speed_limit = MAX_SPEED

# ==============================
# INIT
# ==============================
sio = socketio.Server(async_mode="eventlet", cors_allowed_origins="*")
app = flask.Flask(__name__)
application = socketio.WSGIApp(sio, app)
model = None

# ==============================
# HELPER FUNCTIONS
# ==============================
def send_control(steering_angle, throttle):
    print(f"➡️ Emit steer → Steering: {steering_angle:.4f}, Throttle: {throttle:.4f}")
    try:
        sio.emit("steer", data={
            "steering_angle": str(steering_angle),
            "throttle": str(throttle)
        })
    except Exception as e:
        print("Emit error:", e)


def preprocess_image(img):
    img = np.asarray(img)
    img = utils.preprocess(img)
    img = np.array([img])  # Add batch dimension
    return img


def handle_data(sid, data):
    print("----- Telemetry event -----")
    if data:
        print("Data keys:", data.keys())
        speed = float(data.get("speed", 0))
        print("Speed received:", speed)

        # Decode image
        image = Image.open(BytesIO(base64.b64decode(data["image"])))
        print("Image size:", image.size)
        image_array = preprocess_image(image)
        print("Image array shape:", image_array.shape)

        # Predict steering angle
        try:
            steering_angle = float(model.predict(image_array, batch_size=1))
        except Exception as e:
            print("Model prediction error:", e)
            steering_angle = 0.0

        # Adjust speed limit
        global speed_limit
        if speed > speed_limit:
            speed_limit = MIN_SPEED
        else:
            speed_limit = MAX_SPEED

        # Compute throttle
        throttle = 1.0 - steering_angle**2 - (speed / speed_limit)**2

        print(f"Steering: {steering_angle:.4f}, Throttle: {throttle:.4f}, Speed: {speed:.2f}")
        send_control(steering_angle, throttle)
    else:
        print("No data received, sending zeros")
        send_control(0, 0)

# ==============================
# SOCKET EVENTS
# ==============================
@sio.on("telemetry")
def telemetry(sid, data):
    handle_data(sid, data)

@sio.on("*")
def catch_all(event, sid, data=None):
    print(f"🔥 Received event: {event}, type: {type(data)}")
    if isinstance(data, dict) and "image" in data:
        handle_data(sid, data)
    elif isinstance(data, str):
        try:
            parsed = json.loads(data)
            if "speed" in parsed and "image" in parsed:
                handle_data(sid, parsed)
        except Exception as e:
            print("⚠️ Could not parse:", e)

@sio.on("connect")
def connect(sid, environ):
    print("✅ Simulator connected!", sid)
    send_control(0.0, 0.3)  # test

@sio.on("disconnect")
def disconnect(sid):
    print("Simulator disconnected!", sid)

# ==============================
# MAIN
# ==============================
if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}. Chạy model.py trước để train!")

    print("Loading model...")
    model = load_model(MODEL_PATH, custom_objects={'Normalize': Normalize})
    print("✅ Loaded model:", MODEL_PATH)

    print("🚀 Server started on port 4567, waiting for simulator...")
    eventlet.wsgi.server(eventlet.listen(("", 4567)), application)
