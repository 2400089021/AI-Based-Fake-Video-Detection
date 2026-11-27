# AI-Based Fake Video Detection System

**DeepGuard – AI Video Forensics**

## Project Overview
The AI-Based Fake Video Detection System is a deep learning-based application designed to identify potentially manipulated videos by analyzing facial features in video frames.

The system uses the EfficientNet-B0 model with transfer learning to classify uploaded videos into three categories:
- Likely Real
- Likely Fake
- Uncertain

## Technologies Used
- **Python** – Programming language
- **PyTorch** – Deep learning framework
- **EfficientNet-B0** – Image classification model
- **OpenCV** – Video processing and face detection
- **Haar Cascade** – Face detection
- **Flask** – Web application development
- **MLflow** – Experiment tracking
- **Torchvision** – Image transformations and pretrained models

## Key Features
- Upload and analyze video files.
- Extract frames from uploaded videos.
- Detect and crop facial regions.
- Classify facial images using EfficientNet-B0.
- Generate video-level predictions using average model scores.
- Display Likely Real, Likely Fake, or Uncertain results.
- Track model training experiments using MLflow.
- User-friendly web interface with dashboard and analysis pages.

## Dataset
The project uses a subset of the SDFVD (Synthetic and DeepFake Video Dataset).

- Total source videos: 30
- Real videos: 15
- Fake videos: 15
- Five frames initially extracted from each source video.
- Dataset divided into training, validation, and testing sets based on source videos.

## Model Details
- Model: EfficientNet-B0
- Approach: Transfer Learning
- Framework: PyTorch
- Classes: Real and Fake
- Training Environment: CPU

The model predicts real and fake probabilities for facial images. These scores are combined to generate a video-level result. If the scores are too close, the system displays an Uncertain result.

## Project Structure

```text
AI-Based-Fake-Video-Detection/
│
├── app.py
├── .gitignore
├── README.md
│
├── src/
│   ├── dataset_frames.py
│   ├── dataset_face_cropping.py
│   ├── split_dataset.py
│   ├── train_efficientnet.py
│   ├── evaluate_efficientnet.py
│   ├── predict_video.py
│   ├── test_all_videos.py
│   └── other supporting scripts
│
├── data/       (Local dataset - not uploaded)
└── models/     (Local trained models - not uploaded)
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/2400089021/AI-Based-Fake-Video-Detection.git
```

### 2. Navigate to the Project Folder

```bash
cd AI-Based-Fake-Video-Detection
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment (Windows)

```bash
.venv\Scripts\activate
```

### 5. Install Required Libraries

```bash
pip install flask opencv-python torch torchvision mlflow pillow numpy
```

### 6. Prepare Local Files

The dataset and trained model files are excluded from this GitHub repository. Prepare the dataset and place the trained model checkpoint in the required local project folders before running the application.

### 7. Run the Web Application

```bash
python app.py
```

Open the application in your browser at:

```text
http://127.0.0.1:5000
```

### 8. Open MLflow Dashboard

```bash
mlflow ui --port 5001
```

Open:

```text
http://127.0.0.1:5001
```

## Evaluation Results

The current prototype produced the following preliminary results:

| Evaluation | Result |
|---|---:|
| Image-level accuracy | 66.67% |
| Correct video predictions | 15 |
| Incorrect video predictions | 4 |
| Uncertain predictions | 11 |
| Accuracy on definite predictions | 78.95% |
| Prediction coverage | 63.33% |

These results are based on a limited dataset and do not represent guaranteed real-world deepfake detection performance.

## Future Enhancements
- Increase dataset size and diversity.
- Improve face detection and classification accuracy.
- Explore advanced deepfake detection models.
- Deploy the application on a cloud platform.
- Implement automated model monitoring and deployment.

## Disclaimer
This project is developed as an academic research prototype. Its predictions are intended to assist preliminary video analysis and should not be treated as definitive proof of video authenticity.

## Project Team

This project was developed collaboratively by:

- M. Harika
- B. Hemanth Varma

## Institution

Koneru Lakshmaiah Education Foundation (KLEF)
Department of Artificial Intelligence and Data Science
