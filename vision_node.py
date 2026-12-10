"""Affiche le flux MJPEG du simulateur avec OpenCV.

Lancer Flask et démarrer le flux dans l'interface avant d'exécuter ce fichier.
"""

import argparse

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description="View the Delta simulator camera stream.")
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:5000/video_feed",
        help="MJPEG stream URL",
    )
    args = parser.parse_args()

    capture = cv2.VideoCapture(args.url)
    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open {args.url}. Start video publishing in the Flask interface first."
        )

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            cv2.imshow("Delta robot camera", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
