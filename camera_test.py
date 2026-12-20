
import cv2
import time

print("Starting webcam test...")

# Try Windows Media Foundation backend
cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

if not cap.isOpened():
    print("MSMF failed. Trying DirectShow...")
    cap.release()
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("ERROR: Unable to open webcam.")
    exit()

# Set resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Allow camera to initialize
time.sleep(2)

print("Camera opened!")

while True:

    success, frame = cap.read()

    if not success or frame is None:
        print("Unable to read frame.")
        break

    print(
        "Frame brightness:",
        round(frame.mean(), 2),
        end="\r"
    )

    # Display webcam
    cv2.imshow("Webcam Diagnostic", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
