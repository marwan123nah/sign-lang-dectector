"""Preview the camera and verify landmark detection without loading a model."""

import cv2
import mediapipe as mp

from landmarks import FEATURE_COUNT, LandmarkExtractor


def main() -> None:
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        raise SystemExit("Cannot open webcam. Check camera permissions.")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    extractor = LandmarkExtractor(static_image_mode=False)
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Camera frame unavailable.")
                break
            features, landmarks = extractor.process(frame)
            if landmarks is None:
                status = "No hand found"
            else:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame,
                    landmarks,
                    mp.solutions.hands.HAND_CONNECTIONS,
                )
                status = f"Hand found · {len(features) if features is not None else FEATURE_COUNT} features"
            cv2.putText(frame, status, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 220, 120), 2)
            cv2.imshow("ASL Landmark Camera Test", cv2.flip(frame, 1))
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break
    finally:
        camera.release()
        extractor.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
