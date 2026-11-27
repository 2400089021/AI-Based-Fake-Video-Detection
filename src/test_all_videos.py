
from pathlib import Path
import subprocess
import sys

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(r"C:\FakeVideoDetection")

VIDEO_DIR = PROJECT_DIR / "data" / "dataset"

PREDICT_SCRIPT = PROJECT_DIR / "src" / "predict_video.py"

video_results = []


# ==========================================
# 2. TEST ALL VIDEOS
# ==========================================

for label in ["real", "fake"]:

    folder = VIDEO_DIR / label

    print(f"\n{'=' * 45}")
    print(f"Testing {label.upper()} videos")
    print("=" * 45)

    for video_path in sorted(folder.glob("*.mp4")):

        print(f"\nTesting: {video_path.name}")

        result = subprocess.run(
            [
                sys.executable,
                str(PREDICT_SCRIPT),
                str(video_path)
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace"
        )

        print(result.stdout)

        if result.returncode != 0:

            print("Error while testing:", video_path.name)
            print(result.stderr)

            video_results.append(
                (video_path.name, label, "error")
            )

            continue

        output = result.stdout

        if "Preliminary result: LIKELY FAKE" in output:
            predicted = "fake"

        elif "Preliminary result: LIKELY REAL" in output:
            predicted = "real"

        else:
            predicted = "uncertain"

        video_results.append(
            (video_path.name, label, predicted)
        )


# ==========================================
# 3. VIDEO-LEVEL SUMMARY
# ==========================================

print("\n" + "=" * 50)
print("FINAL VIDEO-LEVEL SUMMARY")
print("=" * 50)

total_videos = len(video_results)

correct = 0
wrong = 0
uncertain = 0
errors = 0
evaluated = 0

for name, actual, predicted in video_results:

    if predicted == "error":

        errors += 1

        print(
            f"{name}: Actual={actual}, "
            "Prediction=ERROR"
        )

    elif predicted == "uncertain":

        uncertain += 1

        print(
            f"{name}: Actual={actual}, "
            "Predicted=UNCERTAIN"
        )

    else:

        evaluated += 1

        is_correct = actual == predicted

        if is_correct:
            correct += 1
            status = "CORRECT"

        else:
            wrong += 1
            status = "WRONG"

        print(
            f"{name}: Actual={actual}, "
            f"Predicted={predicted}, {status}"
        )


# ==========================================
# 4. CALCULATE PERFORMANCE
# ==========================================

print("\n" + "=" * 50)
print("PERFORMANCE METRICS")
print("=" * 50)

print("Total videos:", total_videos)
print("Correct predictions:", correct)
print("Wrong predictions:", wrong)
print("Uncertain predictions:", uncertain)
print("Prediction errors:", errors)
print("Videos with definite predictions:", evaluated)

# Accuracy among definite predictions
accuracy = (
    100 * correct / evaluated
    if evaluated else 0
)

# Coverage among successfully processed videos
processed = total_videos - errors

coverage = (
    100 * evaluated / processed
    if processed else 0
)

print(f"\nAccuracy (definite predictions): {accuracy:.2f}%")
print(f"Prediction coverage: {coverage:.2f}%")

print("\nNote:")
print("Accuracy excludes uncertain and error predictions.")
print("Results are preliminary and do not prove reliable detection.")

print("\nVideo evaluation completed!")
