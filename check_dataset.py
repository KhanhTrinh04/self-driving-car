import socketio

sio = socketio.Client()

@sio.event
def connect():
    print("Connected to server!")

@sio.event
def disconnect():
    print("Disconnected!")

sio.connect("http://127.0.0.1:4567")
