
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models
from torchvision.models import EfficientNet_B0_Weights

# ==========================================
# 1. Dataset and model paths
# ==========================================

DATA_DIR = Path(r"C:\FakeVideoDetection\data\split_dataset")

MODEL_PATH = Path(
    r"C:\FakeVideoDetection\models\efficientnet_fake_video.pth"
)

device = torch.device("cpu")

# ==========================================
# 2. Load saved model checkpoint
# ==========================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

classes = checkpoint["classes"]

print("Checkpoint classes:", classes)

# ==========================================
# 3. Prepare test dataset
# ==========================================

weights = EfficientNet_B0_Weights.DEFAULT
transform = weights.transforms()

test_data = datasets.ImageFolder(
    DATA_DIR / "test",
    transform=transform
)

print("Test dataset classes:", test_data.classes)
print("Test class mapping:", test_data.class_to_idx)

# Verify class mapping
if classes != test_data.classes:
    raise ValueError(
        "ERROR: Checkpoint and test dataset class mappings do not match!"
    )

test_loader = DataLoader(
    test_data,
    batch_size=4,
    shuffle=False
)

test_paths = [item[0] for item in test_data.samples]

print("Test images:", len(test_data))

# ==========================================
# 4. Recreate EfficientNet-B0 model
# ==========================================

model = models.efficientnet_b0(weights=None)

input_features = model.classifier[1].in_features

model.classifier[1] = nn.Linear(
    input_features,
    len(classes)
)

model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(device)
model.eval()

print("EfficientNet-B0 model loaded successfully!")

# ==========================================
# 5. Initialize evaluation counters
# ==========================================

correct = 0
total = 0

class_correct = [0] * len(classes)
class_total = [0] * len(classes)

wrong_predictions = []

# ==========================================
# 6. Evaluate test dataset
# ==========================================

with torch.no_grad():

    index = 0

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        for label, prediction in zip(labels, predictions):

            actual = label.item()
            predicted = prediction.item()

            class_total[actual] += 1

            if actual == predicted:

                class_correct[actual] += 1
                correct += 1

            else:

                wrong_predictions.append(
                    (
                        test_paths[index],
                        classes[actual],
                        classes[predicted]
                    )
                )

            total += 1
            index += 1

# ==========================================
# 7. Calculate overall test accuracy
# ==========================================

accuracy = (
    100 * correct / total
    if total > 0 else 0
)

print("\n================================")
print("   EfficientNet-B0 Test Results")
print("================================")

print("Classes:", classes)
print("Test images:", total)

print(
    f"Correct predictions: {correct}/{total}"
)

print(
    f"Test accuracy: {accuracy:.2f}%"
)

# ==========================================
# 8. Class-wise accuracy
# ==========================================

print("\nClass-wise Results")
print("------------------")

for i, name in enumerate(classes):

    class_acc = (
        100 * class_correct[i] / class_total[i]
        if class_total[i] > 0 else 0
    )

    print(
        f"{name}: {class_correct[i]}/"
        f"{class_total[i]} correct "
        f"({class_acc:.2f}%)"
    )

# ==========================================
# 9. Display incorrect predictions
# ==========================================

print("\nWrong Predictions")
print("-----------------")

if wrong_predictions:

    for path, actual, predicted in wrong_predictions:

        print("Image:", path)
        print("Actual:", actual)
        print("Predicted:", predicted)
        print()

else:

    print("No wrong predictions on this test set.")

# ==========================================
# 10. Final summary
# ==========================================

print("\n================================")
print("          FINAL SUMMARY")
print("================================")

print(f"Correct predictions: {correct}/{total}")

print(f"Test accuracy: {accuracy:.2f}%")

for i, name in enumerate(classes):

    class_acc = (
        100 * class_correct[i] / class_total[i]
        if class_total[i] > 0 else 0
    )

    print(
        f"{name}: {class_correct[i]}/"
        f"{class_total[i]} correct "
        f"({class_acc:.2f}%)"
    )

print("\nEvaluation completed successfully!")
