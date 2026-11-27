
from pathlib import Path
import copy
from collections import Counter

import torch
import torch.nn as nn
import mlflow

from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import EfficientNet_B0_Weights


# ==========================================
# 1. PROJECT PATHS AND DEVICE
# ==========================================

DATA_DIR = Path(r"C:\FakeVideoDetection\data\split_dataset")
MODEL_DIR = Path(r"C:\FakeVideoDetection\models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "efficientnet_fake_video.pth"

device = torch.device("cpu")

print("Device:", device)


# ==========================================
# 2. IMAGE PREPROCESSING
# ==========================================

weights = EfficientNet_B0_Weights.DEFAULT

# Training transformations
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=5),
    weights.transforms(),
])

# Validation transformations
val_transform = weights.transforms()


# ==========================================
# 3. LOAD DATASETS
# ==========================================

train_data = datasets.ImageFolder(
    DATA_DIR / "train",
    transform=train_transform
)

val_data = datasets.ImageFolder(
    DATA_DIR / "val",
    transform=val_transform
)

print("Training class mapping:", train_data.class_to_idx)
print("Training class counts:", Counter(train_data.targets))

print("Validation class mapping:", val_data.class_to_idx)
print("Validation class counts:", Counter(val_data.targets))

# Verify class mapping
if train_data.classes != val_data.classes:
    raise ValueError("Training and validation classes do not match!")

print("Classes:", train_data.classes)
print("Training images:", len(train_data))
print("Validation images:", len(val_data))


# ==========================================
# 4. CREATE DATA LOADERS
# ==========================================

train_loader = DataLoader(
    train_data,
    batch_size=4,
    shuffle=True
)

val_loader = DataLoader(
    val_data,
    batch_size=4,
    shuffle=False
)


# ==========================================
# 5. LOAD PRETRAINED EFFICIENTNET-B0
# ==========================================

model = models.efficientnet_b0(weights=weights)

# Freeze all pretrained feature layers
for parameter in model.features.parameters():
    parameter.requires_grad = False

# Fine-tune the final feature block
for parameter in model.features[-1].parameters():
    parameter.requires_grad = True

# Replace final classification layer
input_features = model.classifier[1].in_features

model.classifier[1] = nn.Linear(
    input_features,
    len(train_data.classes)
)

model = model.to(device)


# ==========================================
# 6. LOSS FUNCTION AND OPTIMIZER
# ==========================================

criterion = nn.CrossEntropyLoss()

FEATURES_LR = 0.00001
CLASSIFIER_LR = 0.0001

optimizer = torch.optim.Adam(
    [
        {
            "params": model.features[-1].parameters(),
            "lr": FEATURES_LR
        },
        {
            "params": model.classifier.parameters(),
            "lr": CLASSIFIER_LR
        }
    ]
)

EPOCHS = 15
BATCH_SIZE = 4


# ==========================================
# 7. MLflow EXPERIMENT TRACKING
# ==========================================

mlflow.set_experiment("Fake_Video_Detection")

best_accuracy = -1
best_weights = copy.deepcopy(model.state_dict())

try:

    with mlflow.start_run():

        # Log model parameters
        mlflow.log_param("model", "EfficientNet-B0")
        mlflow.log_param("optimizer", "Adam")
        mlflow.log_param("epochs", EPOCHS)
        mlflow.log_param("batch_size", BATCH_SIZE)

        mlflow.log_param(
            "learning_rate_features",
            FEATURES_LR
        )

        mlflow.log_param(
            "learning_rate_classifier",
            CLASSIFIER_LR
        )

        mlflow.log_param(
            "training_images",
            len(train_data)
        )

        mlflow.log_param(
            "validation_images",
            len(val_data)
        )


        # ==========================================
        # 8. MODEL TRAINING
        # ==========================================

        for epoch in range(EPOCHS):

            model.train()

            total_loss = 0.0

            for images, labels in train_loader:

                images = images.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                outputs = model(images)

                loss = criterion(outputs, labels)

                loss.backward()

                optimizer.step()

                total_loss += loss.item()


            # ==========================================
            # 9. VALIDATION
            # ==========================================

            model.eval()

            correct = 0
            total = 0

            with torch.no_grad():

                for images, labels in val_loader:

                    images = images.to(device)
                    labels = labels.to(device)

                    outputs = model(images)

                    predictions = outputs.argmax(dim=1)

                    correct += (
                        predictions == labels
                    ).sum().item()

                    total += labels.size(0)


            # Calculate metrics
            accuracy = (
                100 * correct / total
                if total else 0
            )

            average_loss = (
                total_loss / max(1, len(train_loader))
            )


            # ==========================================
            # 10. LOG METRICS TO MLFLOW
            # ==========================================

            mlflow.log_metric(
                "validation_accuracy",
                accuracy,
                step=epoch + 1
            )

            mlflow.log_metric(
                "training_loss",
                average_loss,
                step=epoch + 1
            )


            # Display epoch results
            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Loss: {average_loss:.4f} | "
                f"Validation accuracy: {accuracy:.2f}%"
            )


            # Save best model weights
            if accuracy > best_accuracy:

                best_accuracy = accuracy

                best_weights = copy.deepcopy(
                    model.state_dict()
                )


        # ==========================================
        # 11. SAVE BEST MODEL
        # ==========================================

        model.load_state_dict(best_weights)

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "classes": train_data.classes,
                "architecture": "efficientnet_b0",
            },
            MODEL_PATH
        )


        # ==========================================
        # 12. LOG FINAL METRIC
        # ==========================================

        mlflow.log_metric(
            "best_validation_accuracy",
            best_accuracy
        )

        print("\nTraining completed successfully!")

        print(
            "Best validation accuracy:",
            best_accuracy
        )

        print("Saved model:", MODEL_PATH)


finally:

    # Safely close MLflow run if one is active
    if mlflow.active_run() is not None:
        mlflow.end_run()
