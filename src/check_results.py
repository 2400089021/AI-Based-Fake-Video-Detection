
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models
from torchvision.models import EfficientNet_B0_Weights

DATA_DIR = Path(r"C:\FakeVideoDetection\data\split_dataset")
MODEL_PATH = Path(
    r"C:\FakeVideoDetection\models\efficientnet_fake_video.pth"
)

device = torch.device("cpu")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

classes = checkpoint["classes"]
transform = EfficientNet_B0_Weights.DEFAULT.transforms()

test_data = datasets.ImageFolder(
    DATA_DIR / "test",
    transform=transform
)

test_loader = DataLoader(
    test_data,
    batch_size=4,
    shuffle=False
)

model = models.efficientnet_b0(weights=None)
input_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(input_features, len(classes))

model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

# Confusion matrix
matrix = torch.zeros(len(classes), len(classes), dtype=torch.int64)

with torch.inference_mode():
    for images, labels in test_loader:
        outputs = model(images.to(device))
        predictions = outputs.argmax(dim=1)

        for actual, predicted in zip(labels, predictions):
            matrix[actual.item(), predicted.item()] += 1

print("\nCONFUSION MATRIX")
print("Rows = Actual class")
print("Columns = Predicted class")
print("Class order:", classes)
print(matrix)

print("\nCLASS-WISE RESULTS")
for i, name in enumerate(classes):
    total = matrix[i].sum().item()
    correct = matrix[i, i].item()
    accuracy = 100 * correct / total if total else 0

    print(f"{name}: {correct}/{total} correct ({accuracy:.2f}%)")

total_images = matrix.sum().item()
correct_images = matrix.diag().sum().item()
accuracy = 100 * correct_images / total_images if total_images else 0

print(f"\nOverall test accuracy: {accuracy:.2f}%")
print(f"Correct predictions: {correct_images}/{total_images}")
