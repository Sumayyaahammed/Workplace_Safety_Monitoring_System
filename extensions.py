
from flask_socketio import SocketIO

# Shared SocketIO instance for real-time alerts
socketio = SocketIO(async_mode="threading")

