from flask import Flask, Response
import cv2
import dlib
from scipy.spatial import distance
from imutils import face_utils

app = Flask(__name__)

# -------- GLOBAL STATUS --------
current_status = "ACTIVE"

# -------- FUNCTIONS --------
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    A = distance.euclidean(mouth[2], mouth[10])
    B = distance.euclidean(mouth[4], mouth[8])
    C = distance.euclidean(mouth[0], mouth[6])
    return (A + B) / (2.0 * C)

# -------- LOAD MODELS --------
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
(mStart, mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]

cap = cv2.VideoCapture(0)

def generate_frames():
    global current_status

    EAR_THRESHOLD = 0.25
    MAR_THRESHOLD = 0.75

    FRAME_COUNT = 0
    YAWN_COUNT = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray)

        status = "ACTIVE"
        alert_text = ""

        for face in faces:
            shape = predictor(gray, face)
            shape = face_utils.shape_to_np(shape)

            leftEye = shape[lStart:lEnd]
            rightEye = shape[rStart:rEnd]
            mouth = shape[mStart:mEnd]

            ear = (eye_aspect_ratio(leftEye) + eye_aspect_ratio(rightEye)) / 2.0
            mar = mouth_aspect_ratio(mouth)

            # -------- EYE --------
            if ear < EAR_THRESHOLD:
                FRAME_COUNT += 1
            else:
                FRAME_COUNT = 0

            # -------- YAWN --------
            if mar > MAR_THRESHOLD:
                YAWN_COUNT += 1
            else:
                YAWN_COUNT = 0

            # -------- ALERTS --------
            if FRAME_COUNT > 7:
                status = "ALERT: DROWSY"
                alert_text = "WAKE UP!"

            if YAWN_COUNT > 10:
                status = "ALERT: YAWNING"
                alert_text = "YOU ARE YAWNING!"

            # -------- DISPLAY --------
            cv2.putText(frame, status, (20,40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

            cv2.putText(frame, alert_text, (20,80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        current_status = status

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# -------- VIDEO STREAM --------
@app.route('/video')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# -------- STATUS --------
@app.route('/status')
def get_status():
    return current_status

# -------- MAIN PAGE --------
@app.route('/')
def index():
    return """
    <html>
    <body>
        <h2>Driver Monitoring System</h2>
        <img src="/video" width="100%">

        <audio id="alarm" src="https://www.soundjay.com/button/beep-07.wav"></audio>

        <script>
        setInterval(() => {
            fetch('/status')
            .then(res => res.text())
            .then(data => {
                if (data.includes("ALERT")) {
                    document.getElementById("alarm").play();
                    alert(data);
                }
            });
        }, 2000);
        </script>
    </body>
    </html>
    """

# -------- RUN --------
app.run(host='0.0.0.0', port=5001)
