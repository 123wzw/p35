import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist
import winsound
import threading

def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

def mouth_aspect_ratio(mouth):
    A = dist.euclidean(mouth[3], mouth[9])
    B = dist.euclidean(mouth[4], mouth[8])
    C = dist.euclidean(mouth[5], mouth[7])
    D = dist.euclidean(mouth[0], mouth[6])
    mar = (A + B + C) / (3.0 * D)
    return mar

def adjust_gamma(image, gamma=1.0):
    inv_gamma = 1.0 / gamma
    table = np.array([
        ((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)
    ]).astype("uint8")
    return cv2.LUT(image, table)

def preprocess_for_detection(gray):
    brightness = np.mean(gray)
    if brightness < 80:
        gamma = 1.8
    elif brightness < 120:
        gamma = 1.4
    elif brightness > 200:
        gamma = 0.7
    else:
        gamma = 1.0
    gray = adjust_gamma(gray, gamma=gamma)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    return gray

EYE_AR_THRESH = 0.2
EYE_AR_CONSEC_FRAMES = 30
MAR_THRESH = 0.55
MAR_CONSEC_FRAMES = 15

EYE_COUNTER = 0
MAR_COUNTER = 0
EYE_ALARM = False
MAR_ALARM = False
SHOW_PROCESSED = False

def sound_alarm(level=1):
    if level == 2:
        winsound.Beep(800, 300)
        winsound.Beep(600, 300)
        winsound.Beep(800, 300)
    else:
        winsound.Beep(1000, 500)

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

(lStart, lEnd) = (42, 48)
(rStart, rEnd) = (48, 54)
(mStart, mEnd) = (48, 68)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("无法打开摄像头")
    exit()

print("摄像头已打开，按 'q' 退出，按 'p' 切换预处理画面预览")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    gray_processed = preprocess_for_detection(gray)

    rects = detector(gray_processed, 1)

    for rect in rects:
        shape = predictor(gray_processed, rect)
        shape_np = np.zeros((68, 2), dtype=int)
        for i in range(0, 68):
            shape_np[i] = (shape.part(i).x, shape.part(i).y)

        leftEye = shape_np[lStart:lEnd]
        rightEye = shape_np[rStart:rEnd]
        mouth = shape_np[mStart:mEnd]

        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0
        mar = mouth_aspect_ratio(mouth)

        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        mouthHull = cv2.convexHull(mouth)
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [mouthHull], -1, (0, 200, 255), 1)

        if ear < EYE_AR_THRESH:
            EYE_COUNTER += 1
        else:
            EYE_COUNTER = 0
            EYE_ALARM = False

        if EYE_COUNTER >= EYE_AR_CONSEC_FRAMES:
            EYE_ALARM = True

        if mar > MAR_THRESH:
            MAR_COUNTER += 1
        else:
            MAR_COUNTER = 0
            MAR_ALARM = False

        if MAR_COUNTER >= MAR_CONSEC_FRAMES:
            MAR_ALARM = True

        x1, y1 = rect.left(), rect.top()
        x2, y2 = rect.right(), rect.bottom()

        if EYE_ALARM and MAR_ALARM:
            if not any(t.name == "alarm_thread" for t in threading.enumerate()):
                t = threading.Thread(target=sound_alarm, args=(2,), name="alarm_thread")
                t.daemon = True
                t.start()
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(frame, "EXTREME FATIGUE!", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        elif EYE_ALARM:
            if not any(t.name == "alarm_thread" for t in threading.enumerate()):
                t = threading.Thread(target=sound_alarm, args=(1,), name="alarm_thread")
                t.daemon = True
                t.start()
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, "EYE FATIGUE!", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        elif MAR_ALARM:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
            cv2.putText(frame, "YAWNING!", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

        cv2.putText(frame, "EAR: {:.3f}".format(ear), (300, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(frame, "MAR: {:.3f}".format(mar), (300, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

    if SHOW_PROCESSED:
        display = cv2.cvtColor(gray_processed, cv2.COLOR_GRAY2BGR)
        cv2.putText(display, "PREPROCESSED VIEW", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Fatigue Detection", display)
    else:
        cv2.imshow("Fatigue Detection", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('p'):
        SHOW_PROCESSED = not SHOW_PROCESSED

cap.release()
cv2.destroyAllWindows()