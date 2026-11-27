
import cv2
from pathlib import Path

# Original dataset folders
dataset_path = Path(r"C:\FakeVideoDetection\data\dataset")

# Extracted frames destination
output_path = Path(r"C:\FakeVideoDetection\data\dataset_frames")

# Number of frames to extract from each video
FRAMES_PER_VIDEO = 5

for label in ["real", "fake"]:
    input_folder = dataset_path / label
    save_folder = output_path / label
    save_folder.mkdir(parents=True, exist_ok=True)

    videos = sorted(input_folder.glob("*.mp4"))
    print(f"\nProcessing {label.upper()} videos: {len(videos)}")

    for video_path in videos:
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print(f"Could not open: {video_path.name}")
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames <= 0:
            print(f"No frames found: {video_path.name}")
            cap.release()
            continue

        # Select up to 5 evenly spaced frames
        frame_numbers = sorted(set(
            int(i * (total_frames - 1) / (FRAMES_PER_VIDEO - 1))
            for i in range(FRAMES_PER_VIDEO)
        )) if total_frames > 1 else [0]

        saved = 0

        for frame_number in frame_numbers:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            success, frame = cap.read()

            if success:
                output_file = (
                    save_folder /
                    f"{video_path.stem}_frame_{frame_number:06d}.jpg"
                )

                if cv2.imwrite(str(output_file), frame):
                    saved += 1

        cap.release()
        print(f"{video_path.name}: saved {saved} frames")

print("\nFrame extraction completed!")
print(f"Output folder: {output_path}")
