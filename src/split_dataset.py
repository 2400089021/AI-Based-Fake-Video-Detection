
from pathlib import Path
import random
import shutil

random.seed(42)

dataset_path = Path(r"C:\FakeVideoDetection\data\dataset_faces")
output_path = Path(r"C:\FakeVideoDetection\data\split_dataset")

if output_path.exists():
    shutil.rmtree(output_path)

output_path.mkdir(parents=True, exist_ok=True)

# Each original video has 5 face crops.
# Split by original video ID, not individual frames.
for label in ["real", "fake"]:
    files = sorted((dataset_path / label).glob("*.jpg"))

    # Group files by source video name.
    groups = {}
    for file in files:
        # Example: v1_frame_000000_face.jpg -> v1
        video_id = file.name.split("_frame_")[0]
        groups.setdefault(video_id, []).append(file)

    video_ids = sorted(groups)
    random.shuffle(video_ids)

    n = len(video_ids)
    n_train = max(1, int(n * 0.70))
    n_val = max(1, int(n * 0.15))

    train_ids = video_ids[:n_train]
    val_ids = video_ids[n_train:n_train + n_val]
    test_ids = video_ids[n_train + n_val:]

    for split, ids in [
        ("train", train_ids),
        ("val", val_ids),
        ("test", test_ids),
    ]:
        destination = output_path / split / label
        destination.mkdir(parents=True, exist_ok=True)

        for video_id in ids:
            for file in groups[video_id]:
                shutil.copy2(file, destination / file.name)

    print(
        f"{label}: {len(train_ids)} train videos, "
        f"{len(val_ids)} validation videos, "
        f"{len(test_ids)} test videos"
    )

print(f"\nSplit complete: {output_path}")
