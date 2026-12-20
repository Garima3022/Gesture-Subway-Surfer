from bluestacks_controller import BlueStacksController
from collections import deque


class GestureController:

    def __init__(self):

        # Store recent finger counts for stable detection
        self.gesture_history = deque(maxlen=5)

        # Number of matching frames required
        self.required_frames = 4

        # Finger count to action mapping
        self.gesture_map = {
            0: "NO MOVEMENT",
            1: "LEFT",
            2: "RIGHT",
            3: "JUMP",
            4: "ROLL"
        }

    def count_fingers(self, hand_landmarks):

        finger_tips = [8, 12, 16, 20]
        finger_pips = [6, 10, 14, 18]

        fingers_up = 0

        for tip, pip in zip(finger_tips, finger_pips):

            if hand_landmarks[tip].y < hand_landmarks[pip].y:
                fingers_up += 1

        return fingers_up

    def detect_gesture(self, hand_landmarks):

        # Count raised fingers
        finger_count = self.count_fingers(hand_landmarks)

        # Store the count
        self.gesture_history.append(finger_count)

        # Wait for enough frames
        if len(self.gesture_history) < 5:
            return "NO MOVEMENT"

        # Find the most common finger count
        stable_count = max(
            set(self.gesture_history),
            key=self.gesture_history.count
        )

        # Check detection stability
        if self.gesture_history.count(stable_count) < self.required_frames:
            return "NO MOVEMENT"

        # Return corresponding action
        return self.gesture_map[stable_count]
