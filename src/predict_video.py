
from pathlib import Path
import sys

import cv2
import torch
import torch.nn as nn

from PIL import Image
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

MODEL_PATH = Path(
    r"C:\FakeVideoDetection\models\efficientnet_fake_video.pth"
)

device = torch.device("cpu")

MAX_FRAMES = 20

UNCERTAINTY_THRESHOLD = 0.05


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

def load_model():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    classes = checkpoint["classes"]

    if "fake" not in classes or "real" not in classes:
        raise ValueError(
            f"Unexpected model classes: {classes}"
        )

    model = models.efficientnet_b0(weights=None)

    input_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        input_features,
        len(classes)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    return model, classes


# ==========================================
# 3. PREDICT VIDEO
# ==========================================

def predict_video(video_path, model, classes):

    video = cv2.VideoCapture(str(video_path))

    if not video.isOpened():
        print("Error: Could not open the video.")
        return

    transform = EfficientNet_B0_Weights.DEFAULT.transforms()

    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    if face_detector.empty():

        print("Error: Could not load face detector.")

        video.release()

        return

    class_index = {
        name: index
        for index, name in enumerate(classes)
    }

    frame_results = []

    frame_count = 0

    video_fps = video.get(cv2.CAP_PROP_FPS)

    frame_interval = (
        max(1, round(video_fps / 2))
        if video_fps > 0
        else 1
    )

    print("\nStarting video analysis...")

    print("Video:", video_path.name)
    print("Video FPS:", video_fps)
    print("Frame interval:", frame_interval)

    try:

        while len(frame_results) < MAX_FRAMES:

            success, frame = video.read()

            if not success:
                break

            if frame_count % frame_interval == 0:

                gray = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2GRAY
                )

                faces = face_detector.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(30, 30)
                )

                if len(faces) > 0:

                    # Select the largest detected face
                    x, y, w, h = max(
                        faces,
                        key=lambda face: face[2] * face[3]
                    )

                    face_crop = frame[
                        y:y + h,
                        x:x + w
                    ]

                    rgb_face = cv2.cvtColor(
                        face_crop,
                        cv2.COLOR_BGR2RGB
                    )

                    image = Image.fromarray(rgb_face)

                    image_tensor = transform(
                        image
                    ).unsqueeze(0)

                    # Model prediction
                    with torch.inference_mode():

                        output = model(
                            image_tensor.to(device)
                        )

                        probabilities = torch.softmax(
                            output,
                            dim=1
                        )[0]

                    fake_probability = probabilities[
                        class_index["fake"]
                    ].item()

                    real_probability = probabilities[
                        class_index["real"]
                    ].item()

                    predicted_class = (
                        "fake"
                        if fake_probability >= real_probability
                        else "real"
                    )

                    print(
                        f"Frame {frame_count}: "
                        f"Fake={fake_probability:.2%}, "
                        f"Real={real_probability:.2%}, "
                        f"Prediction={predicted_class}"
                    )

                    frame_results.append({

                        "frame": frame_count,

                        "class": predicted_class,

                        "fake_probability": fake_probability,

                        "real_probability": real_probability

                    })

            frame_count += 1

    finally:

        video.release()


    # ==========================================
    # 4. CHECK DETECTED FRAMES
    # ==========================================

    if not frame_results:

        print("\nNo faces detected.")

        print(
            "Try a clear video with a visible face."
        )

        return


    # ==========================================
    # 5. CALCULATE AVERAGE SCORES
    # ==========================================

    fake_scores = [
        result["fake_probability"]
        for result in frame_results
    ]

    real_scores = [
        result["real_probability"]
        for result in frame_results
    ]

    fake_count = sum(
        result["class"] == "fake"
        for result in frame_results
    )

    real_count = sum(
        result["class"] == "real"
        for result in frame_results
    )

    total_frames = len(frame_results)

    average_fake = sum(fake_scores) / total_frames

    average_real = sum(real_scores) / total_frames


    # ==========================================
    # 6. FRAME CONSISTENCY STATISTICS
    # ==========================================

    fake_frame_percentage = (
        100 * fake_count / total_frames
    )

    real_frame_percentage = (
        100 * real_count / total_frames
    )

    fake_score_variance = sum(
        (score - average_fake) ** 2
        for score in fake_scores
    ) / total_frames

    fake_score_std = fake_score_variance ** 0.5


    # ==========================================
    # 7. DISPLAY VIDEO RESULTS
    # ==========================================

    print("\n" + "=" * 45)

    print("VIDEO PREDICTION RESULTS")

    print("=" * 45)

    print("Video:", video_path.name)

    print("Frames analyzed:", total_frames)

    print("Fake frame predictions:", fake_count)

    print("Real frame predictions:", real_count)

    print(f"Average fake score: {average_fake:.2%}")

    print(f"Average real score: {average_real:.2%}")

    print(
        f"Fake frame percentage: "
        f"{fake_frame_percentage:.2f}%"
    )

    print(
        f"Real frame percentage: "
        f"{real_frame_percentage:.2f}%"
    )

    print(
        f"Fake score standard deviation: "
        f"{fake_score_std:.4f}"
    )


    # ==========================================
    # 8. FINAL VIDEO DECISION
    # ==========================================

    score_difference = abs(
        average_fake - average_real
    )

    print("\n" + "=" * 45)

    print("FINAL VIDEO DECISION")

    print("=" * 45)

    if score_difference < UNCERTAINTY_THRESHOLD:

        print("Preliminary result: UNCERTAIN")

        print(
            "The model scores are too close "
            "for a clear decision."
        )

    elif average_fake > average_real:

        print("Preliminary result: LIKELY FAKE")

    else:

        print("Preliminary result: LIKELY REAL")


    # ==========================================
    # 9. IMPORTANT DISCLAIMER
    # ==========================================

    print("\nImportant:")

    print(
        "Scores are model outputs, not verified "
        "probabilities of authenticity."
    )

    print(
        "This is a preliminary result. "
        "The model requires testing on a larger, "
        "independent dataset."
    )


# ==========================================
# 10. MAIN FUNCTION
# ==========================================

if __name__ == "__main__":

    if len(sys.argv) < 2:

        print(
            'Usage: python src\\predict_video.py '
            '"C:\\path\\to\\video.mp4"'
        )

        sys.exit(1)

    video_path = Path(sys.argv[1])

    if not video_path.is_file():

        print(
            "Error: Video file not found:",
            video_path
        )

        sys.exit(1)

    model, classes = load_model()

    print("Model classes:", classes)

    predict_video(
        video_path,
        model,
        classes
    )
