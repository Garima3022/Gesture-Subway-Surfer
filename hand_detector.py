from bluestacks_controller import BlueStacksController
import cv2
import mediapipe as mp
import time

from gesture_controller import GestureController


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_PATH = "models/hand_landmarker.task"

WINDOW_NAME = "Gesture Surfer - Hand Tracking"

FRAME_WIDTH = 640
FRAME_HEIGHT = 480


# ==========================================
# 2. INITIALIZE MEDIAPIPE
# ==========================================

BaseOptions = mp.tasks.BaseOptions

HandLandmarker = mp.tasks.vision.HandLandmarker

HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions

VisionRunningMode = mp.tasks.vision.RunningMode

connections = (
    mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
)


# ==========================================
# 3. CAMERA INITIALIZATION
# ==========================================

def initialize_camera():

    print("Initializing webcam...")

    backends = [
        ("MSMF", cv2.CAP_MSMF),
        ("DSHOW", cv2.CAP_DSHOW)
    ]

    for name, backend in backends:

        print(f"Trying camera backend: {name}")

        cap = cv2.VideoCapture(0, backend)

        if not cap.isOpened():
            cap.release()
            continue

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        time.sleep(2)

        for _ in range(10):

            success, frame = cap.read()

            if success and frame is not None:

                print(f"Camera initialized using {name}")

                return cap, frame

        cap.release()

    raise RuntimeError("Unable to initialize webcam.")


# ==========================================
# 4. DRAW HAND LANDMARKS
# ==========================================

def draw_hand(frame, hand):

    height, width, _ = frame.shape

    # Draw landmark points
    for landmark in hand:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        cv2.circle(
            frame,
            (x, y),
            5,
            (0, 255, 0),
            -1
        )

    # Draw hand connections
    for connection in connections:

        start = hand[connection.start]
        end = hand[connection.end]

        p1 = (
            int(start.x * width),
            int(start.y * height)
        )

        p2 = (
            int(end.x * width),
            int(end.y * height)
        )

        cv2.line(
            frame,
            p1,
            p2,
            (255, 0, 0),
            2
        )


# ==========================================
# 5. MAIN DETECTION LOOP
# ==========================================

def main():

    cap = None

    # Create gesture controller
    gesture_controller = GestureController()
    game_controller = BlueStacksController()
    try:

        cap, first_frame = initialize_camera()

        start_time = time.monotonic()

        options = HandLandmarkerOptions(

            base_options=BaseOptions(
                model_asset_path=MODEL_PATH
            ),

            running_mode=VisionRunningMode.VIDEO,

            num_hands=1,

            min_hand_detection_confidence=0.6,

            min_hand_presence_confidence=0.6,

            min_tracking_confidence=0.6
        )

        with HandLandmarker.create_from_options(options) as detector:

            print("MediaPipe initialized successfully!")
            print("Hand tracking started.")

            while True:

                success, frame = cap.read()

                if not success or frame is None:
                    continue

                # Mirror webcam
                frame = cv2.flip(frame, 1)

                # Convert BGR to RGB
                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                # Create MediaPipe image
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                # Generate timestamp
                timestamp = int(
                    (time.monotonic() - start_time) * 1000
                )

                # Detect hands
                result = detector.detect_for_video(
                    mp_image,
                    timestamp
                )

                # ==================================
                # PROCESS HAND DETECTION
                # ==================================

                gesture = "0"

                if result.hand_landmarks:

                    status = "HAND DETECTED"
                    status_color = (0, 255, 0)

                    # LOOP THROUGH DETECTED HANDS
                    for hand in result.hand_landmarks:

                        # Draw hand landmarks
                        draw_hand(frame, hand)

                        # Detect finger gesture
                        gesture = gesture_controller.detect_gesture(hand)
                        game_controller.perform_action(gesture)

                else:

                    status = "NO HAND DETECTED"
                    status_color = (0, 0, 255)

                    gesture_controller.gesture_history.clear()
                    gesture_controller.last_gesture = "0"
                    game_controller.perform_action("NO MOVEMENT")

                # ==================================
                # DISPLAY INFORMATION
                # ==================================

                cv2.putText(
                    frame,
                    status,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    status_color,
                    2
                )

                cv2.putText(
                    frame,
                    f"Gesture: {gesture}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "1: LEFT | 2: RIGHT | 3: JUMP | 4: ROLL",
                    (20, 420),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )

                cv2.putText(
                    frame,
                    "Press ESC to exit",
                    (20, 450),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )

                # Display webcam
                cv2.imshow(WINDOW_NAME, frame)

                # Exit using ESC
                if cv2.waitKey(1) & 0xFF == 27:
                    break

    except Exception as error:

        print("ERROR:", error)

    finally:

        if cap is not None:
            cap.release()

        cv2.destroyAllWindows()

        print("Hand tracking stopped.")


# ==========================================
# 6. RUN APPLICATION
# ==========================================

if __name__ == "__main__":
    main()
