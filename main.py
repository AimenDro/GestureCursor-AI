"""camera preview and hand detection.

This first file only opens the webcam and draws the hand landmarks.
It does NOT move the mouse yet. Press Q or Esc to close the window.
"""

"""GestureCursor AI - Phase 2: smooth cursor movement.

The app starts in dry-run mode, so the real mouse does not move.
Press D to enable or pause cursor control. Press Q or Esc to close.
"""

import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pyautogui


MODEL_PATH = Path(__file__).resolve().with_name("hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# Camera ke darmiyan wala hissa poori screen par map hoga.
ACTIVE_LEFT = 0.15
ACTIVE_RIGHT = 0.85
ACTIVE_TOP = 0.15
ACTIVE_BOTTOM = 0.85

SMOOTHING = 0.35
DEAD_ZONE_PIXELS = 3

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0


def download_model() -> bool:
    """Download the hand landmark model only when it is missing."""
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 0:
        return True

    print("Pehli dafa hand model download ho raha hai...")
    temporary_path = MODEL_PATH.with_name(MODEL_PATH.name + ".download")

    try:
        urllib.request.urlretrieve(MODEL_URL, temporary_path)
        temporary_path.replace(MODEL_PATH)
        print("Model download complete.")
        return True
    except Exception as error:
        print(f"Model download nahi hua: {error}")
        temporary_path.unlink(missing_ok=True)
        return False


def draw_hand(frame, landmarks) -> None:
    height, width = frame.shape[:2]
    points = [
        (int(landmark.x * width), int(landmark.y * height))
        for landmark in landmarks
    ]

    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (255, 255, 255), 2)

    for point in points:
        cv2.circle(frame, point, 4, (0, 0, 255), -1)

    # Index finger ki tip landmark number 8 hoti hai.
    cv2.circle(frame, points[8], 10, (0, 255, 0), -1)


def draw_active_region(frame) -> None:
    height, width = frame.shape[:2]
    top_left = (int(ACTIVE_LEFT * width), int(ACTIVE_TOP * height))
    bottom_right = (int(ACTIVE_RIGHT * width), int(ACTIVE_BOTTOM * height))
    cv2.rectangle(frame, top_left, bottom_right, (255, 180, 0), 2)


def map_to_screen(x: float, y: float, screen_width: int, screen_height: int):
    """Map the index fingertip from the active camera region to the screen."""
    normalized_x = (x - ACTIVE_LEFT) / (ACTIVE_RIGHT - ACTIVE_LEFT)
    normalized_y = (y - ACTIVE_TOP) / (ACTIVE_BOTTOM - ACTIVE_TOP)

    normalized_x = min(max(normalized_x, 0.0), 1.0)
    normalized_y = min(max(normalized_y, 0.0), 1.0)

    screen_x = int(normalized_x * (screen_width - 1))
    screen_y = int(normalized_y * (screen_height - 1))
    return screen_x, screen_y


def smooth_position(previous, target):
    if previous is None:
        return target

    smoothed_x = previous[0] + (target[0] - previous[0]) * SMOOTHING
    smoothed_y = previous[1] + (target[1] - previous[1]) * SMOOTHING
    return smoothed_x, smoothed_y


def main() -> None:
    if not download_model():
        return

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print(
            "Camera nahi khula. Koi aur app camera use kar rahi hai "
            "to use band karke dobara chalao."
        )
        return

    screen_width, screen_height = pyautogui.size()
    cursor_enabled = False
    smoothed_position = None
    last_sent_position = None
    previous_time = time.time()
    last_timestamp_ms = 0

    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(
            options
        ) as landmarker:
            while True:
                success, frame = camera.read()
                if not success:
                    print("Camera se frame nahi mila.")
                    break

                # Mirror view, taake haath screen par natural lage.
                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb_frame = np.ascontiguousarray(rgb_frame)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )

                timestamp_ms = int(time.monotonic() * 1000)
                timestamp_ms = max(timestamp_ms, last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms,
                )

                draw_active_region(frame)
                target_position = None

                for landmarks in result.hand_landmarks:
                    draw_hand(frame, landmarks)
                    index_tip = landmarks[8]
                    target_position = map_to_screen(
                        index_tip.x,
                        index_tip.y,
                        screen_width,
                        screen_height,
                    )

                if target_position is not None:
                    smoothed_position = smooth_position(
                        smoothed_position,
                        target_position,
                    )
                    cursor_position = (
                        int(smoothed_position[0]),
                        int(smoothed_position[1]),
                    )

                    if cursor_enabled:
                        if (
                            last_sent_position is None
                            or abs(cursor_position[0] - last_sent_position[0])
                            >= DEAD_ZONE_PIXELS
                            or abs(cursor_position[1] - last_sent_position[1])
                            >= DEAD_ZONE_PIXELS
                        ):
                            pyautogui.moveTo(
                                cursor_position[0],
                                cursor_position[1],
                                duration=0,
                            )
                            last_sent_position = cursor_position
                else:
                    cursor_position = None

                current_time = time.time()
                fps = 1 / max(current_time - previous_time, 0.001)
                previous_time = current_time

                mode = "CURSOR ON" if cursor_enabled else "DRY RUN"
                mode_color = (0, 255, 0) if cursor_enabled else (0, 200, 255)

                cv2.putText(
                    frame,
                    f"FPS: {int(fps)}  |  {mode}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    mode_color,
                    2,
                )
                cv2.putText(
                    frame,
                    "D = cursor on/off  |  Q ya Esc = band karo",
                    (10, 62),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

                if cursor_position is not None:
                    cv2.putText(
                        frame,
                        f"Target: {cursor_position[0]}, {cursor_position[1]}",
                        (10, 92),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                    )

                cv2.imshow("GestureCursor AI - Phase 2", frame)
                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), 27):
                    break

                if key == ord("d"):
                    cursor_enabled = not cursor_enabled
                    smoothed_position = None
                    last_sent_position = None
                    print(
                        "Cursor control ON"
                        if cursor_enabled
                        else "Cursor control OFF (dry run)"
                    )
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()