
import cv2
from pathlib import Path

# Input: extracted dataset frames
input_path = Path(r"C:\FakeVideoDetection\data\dataset_frames")

# Output: cropped faces, preserving labels
output_path = Path(r"C:\FakeVideoDetection\data\dataset_faces")

# OpenCV face detector
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_detector = cv2.CascadeClassifier(cascade_path)

if face_detector.empty():
    raise RuntimeError("Could not load the face detector.")

for label in ["real", "fake"]:
    label_input = input_path / label
    label_output = output_path / label
    label_output.mkdir(parents=True, exist_ok=True)

    images = sorted(label_input.glob("*.jpg"))
    saved = 0
    no_face = 0

    print(f"\nProcessing {label.upper()} frames: {len(images)}")

    for image_path in images:
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not read: {image_path.name}")
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        if len(faces) == 0:
            no_face += 1
            continue

        # Crop the largest detected face
        x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
        face_crop = image[y:y+h, x:x+w]

        output_file = label_output / f"{image_path.stem}_face.jpg"

        if cv2.imwrite(str(output_file), face_crop):
            saved += 1

    print(f"Faces saved: {saved}")
    print(f"Frames with no face detected: {no_face}")

print("\nFace cropping completed!")
print(f"Output folder: {output_path}")
