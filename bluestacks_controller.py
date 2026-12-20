
import pyautogui
import time


class BlueStacksController:

    def __init__(self):

        self.last_action_time = 0
        self.cooldown = 0.4

    def perform_action(self, gesture):

        current_time = time.monotonic()

        if current_time - self.last_action_time < self.cooldown:
            return

        keys = {
            "LEFT": "left",
            "RIGHT": "right",
            "JUMP": "up",
            "ROLL": "down"
        }

        if gesture in keys:

            pyautogui.press(keys[gesture])

            self.last_action_time = current_time
            print("Game action:", gesture)
