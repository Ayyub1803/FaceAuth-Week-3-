"""Real-time face recognition with OpenCV and DeepFace (FaceNet512).

Usage:
    python face_recognizer.py register Asha   # SPACE = capture, Q = finish
    python face_recognizer.py run             # live recognition, Q = quit
"""
import argparse
import threading
from pathlib import Path

import cv2
import numpy as np
from deepface import DeepFace

DB_DIR = Path("known_faces")   # known_faces/<name>/<image>.jpg
MODEL = "Facenet512"
DETECTOR = "yunet"             # fast; try "retinaface" for accuracy (slower)
THRESHOLD = 0.30               # max cosine distance counted as a match
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}


def extract_faces(image):
    """Detect all faces and return their boxes and normalized embeddings."""
    try:
        results = DeepFace.represent(
            img_path=image,            # OpenCV BGR array
            model_name=MODEL,
            detector_backend=DETECTOR,
            enforce_detection=True,    # raises ValueError if no face
            align=True,
        )
    except ValueError as error:
        if "could not be detected" in str(error).lower():
            return []
        raise

    faces = []
    for result in results:
        area = result["facial_area"]
        vector = np.array(result["embedding"], dtype=np.float32)
        vector /= np.linalg.norm(vector)
        faces.append(((area["x"], area["y"], area["w"], area["h"]), vector))
    return faces


def open_camera(index):
    camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        raise SystemExit(f"Cannot open webcam {index}. Try --camera 1.")
    return camera


def register(name, camera_index):
    """Save webcam samples of one person."""
    folder = DB_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    camera = open_camera(camera_index)
    number = len(list(folder.glob("*.jpg")))
    message = "SPACE: capture   Q: finish"

    while True:
        ok, frame = camera.read()
        if not ok:
            break

        view = frame.copy()
        cv2.putText(view, message, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2)
        cv2.imshow("Register", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            count = len(extract_faces(frame))
            if count != 1:
                message = f"Need exactly 1 face, found {count}"
                continue
            number += 1
            while (folder / f"{number}.jpg").exists():
                number += 1
            if not cv2.imwrite(str(folder / f"{number}.jpg"), frame):
                raise SystemExit("Could not save the image.")
            message = f"Saved sample {number}"

    camera.release()
    cv2.destroyAllWindows()


def load_database():
    """Compute an embedding for every registered image."""
    names, vectors = [], []
    for path in sorted(DB_DIR.glob("*/*")):
        if path.suffix.lower() not in IMAGE_TYPES:
            continue
        image = cv2.imread(str(path))
        faces = extract_faces(image) if image is not None else []
        if len(faces) != 1:
            print(f"Skipping {path}: expected 1 face, found {len(faces)}")
            continue
        names.append(path.parent.name)
        vectors.append(faces[0][1])

    if not vectors:
        raise SystemExit("No registered faces. Run the 'register' command first.")
    print(f"Loaded {len(vectors)} samples for {len(set(names))} user(s).")
    return names, np.stack(vectors)


def identify(vector, names, vectors):
    """Return (name, distance) of the closest registered sample."""
    distances = 1.0 - vectors @ vector   # cosine distance (unit vectors)
    best = int(np.argmin(distances))
    distance = float(distances[best])
    return (names[best] if distance <= THRESHOLD else "Unknown"), distance


class Recognizer(threading.Thread):
    """Runs the slow model in the background so the video stays smooth."""

    def __init__(self, names, vectors):
        super().__init__(daemon=True)
        self.names, self.vectors = names, vectors
        self.frame = None
        self.results = []
        self.error = None
        self.lock = threading.Lock()
        self.new_frame = threading.Event()
        self.stopped = False

    def submit(self, frame):
        with self.lock:
            self.frame = frame.copy()   # keep only the newest frame
        self.new_frame.set()

    def run(self):
        try:
            while not self.stopped:
                if not self.new_frame.wait(timeout=0.1):
                    continue
                with self.lock:
                    frame = self.frame
                    self.new_frame.clear()
                self.results = [
                    (box, *identify(vector, self.names, self.vectors))
                    for box, vector in extract_faces(frame)
                ]
        except Exception as error:      # report it in the main thread
            self.error = error


def run(camera_index):
    names, vectors = load_database()
    camera = open_camera(camera_index)
    worker = Recognizer(names, vectors)
    worker.start()

    try:
        while True:
            ok, frame = camera.read()
            if not ok or worker.error:
                break
            worker.submit(frame)

            for (x, y, w, h), name, distance in worker.results:
                color = (0, 0, 255) if name == "Unknown" else (0, 200, 0)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, f"{name} ({distance:.2f})",
                            (x, max(y - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            cv2.imshow("Face Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        worker.stopped = True
        worker.join(timeout=2)
        camera.release()
        cv2.destroyAllWindows()

    if worker.error:
        raise worker.error


def main():
    choice = input("Type 1 to register, 2 to recognize: ").strip()

    if choice == "1":
        name = input("Enter your name: ").strip()
        if not name or Path(name).name != name:
            raise SystemExit("Please enter a plain name, e.g. Ayyub")
        register(name, 0)
    elif choice == "2":
        run(0)
    else:
        print("Invalid choice. Run again and type 1 or 2.")

if __name__ == "__main__":
    main()