"""camera preview and hand detection.

This first file only opens the webcam and draws the hand landmarks.
It does NOT move the mouse yet. Press Q or Esc to close the window.
"""

import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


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

                for landmarks in result.hand_landmarks:
                    draw_hand(frame, landmarks)

                current_time = time.time()
                fps = 1 / max(current_time - previous_time, 0.001)
                previous_time = current_time

                cv2.putText(
                    frame,
                    f"FPS: {int(fps)}  |  Q ya Esc = band karo",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

                cv2.imshow("GestureCursor AI - Phase 1", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()