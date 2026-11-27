
from flask import Flask, render_template_string, request
from pathlib import Path
import subprocess
import sys
import re
import uuid

app = Flask(__name__)

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent
PREDICT_SCRIPT = PROJECT_DIR / "src" / "predict_video.py"
UPLOAD_DIR = PROJECT_DIR / "uploads"

UPLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024


# ==========================================
# 2. WEBSITE DESIGN
# ==========================================

HTML = """
<!DOCTYPE html>
<html lang="en">

<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>DeepGuard | AI Video Detection</title>

<style>

:root {
    --sidebar: #102746;
    --primary: #1765c1;
    --primary-dark: #124d91;
    --background: #f3f6fb;
    --text: #172b45;
    --muted: #718198;
    --border: #e1e8f0;
    --white: #ffffff;
}

* {
    margin: 0;
    padding: 0;
    box-sizing: border-box;
}

body {
    font-family: "Segoe UI", Arial, sans-serif;
    background: var(--background);
    color: var(--text);
}

/* =================================
   SIDEBAR
================================= */

.sidebar {
    width: 245px;
    height: 100vh;
    position: fixed;
    top: 0;
    left: 0;
    background: var(--sidebar);
    color: white;
    padding: 28px 18px;
    display: flex;
    flex-direction: column;
    z-index: 10;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 5px 10px 35px;
}

.brand-icon {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    background: #1b68bd;
    display: grid;
    place-items: center;
    font-size: 22px;
}

.brand h2 {
    font-size: 20px;
}

.brand small {
    display: block;
    font-size: 10px;
    color: #a9c4e5;
    margin-top: 3px;
    letter-spacing: 1.5px;
}

.nav-label {
    color: #91a9c5;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.5px;
    padding: 10px 12px;
}

.nav-link {
    display: flex;
    align-items: center;
    gap: 13px;
    padding: 13px 14px;
    margin: 4px 0;
    border-radius: 9px;
    color: #c4d4e8;
    text-decoration: none;
    font-size: 14px;
    cursor: pointer;
    transition: .2s;
}

.nav-link:hover,
.nav-link.active {
    color: white;
    background: #1b4778;
}

.nav-link.active {
    border-left: 3px solid #61a5ff;
}

.sidebar-bottom {
    margin-top: auto;
    border-top: 1px solid #29415f;
    padding: 20px 10px 5px;
    color: #a9c4e5;
    font-size: 12px;
    line-height: 1.8;
}


/* =================================
   MAIN LAYOUT
================================= */

.main {
    margin-left: 245px;
    min-height: 100vh;
}

.topbar {
    height: 76px;
    background: white;
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0 38px;
}

.topbar h3 {
    font-size: 17px;
}

.topbar small {
    color: var(--muted);
    font-size: 12px;
}

.status {
    display: flex;
    align-items: center;
    gap: 8px;
    background: #eaf8ef;
    color: #21834a;
    border-radius: 25px;
    padding: 8px 13px;
    font-size: 12px;
    font-weight: 600;
}

.status-dot {
    width: 8px;
    height: 8px;
    background: #22a65a;
    border-radius: 50%;
}

.content {
    max-width: 1200px;
    margin: auto;
    padding: 32px 38px 45px;
}


/* =================================
   PAGE NAVIGATION
================================= */

.page {
    display: none;
    animation: fadeIn .25s ease;
}

.page.active {
    display: block;
}

@keyframes fadeIn {
    from {
        opacity: 0;
        transform: translateY(8px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

.page-heading {
    margin-bottom: 26px;
}

.page-heading h1 {
    font-size: 27px;
    margin-bottom: 8px;
}

.page-heading p {
    color: var(--muted);
    font-size: 14px;
    line-height: 1.6;
}


/* =================================
   DASHBOARD CARDS
================================= */

.stats-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 18px;
    margin-bottom: 27px;
}

.stat-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 21px;
    box-shadow: 0 3px 12px #163b6410;
}

.stat-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.stat-icon {
    width: 42px;
    height: 42px;
    display: grid;
    place-items: center;
    background: #eaf3ff;
    border-radius: 11px;
    color: var(--primary);
    font-size: 20px;
}

.stat-card h2 {
    margin-top: 16px;
    font-size: 23px;
    color: #18385d;
}

.stat-card p {
    color: var(--muted);
    font-size: 12px;
    margin-top: 5px;
}


/* =================================
   PANELS
================================= */

.panel {
    background: white;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 25px;
    margin-bottom: 23px;
    box-shadow: 0 3px 12px #163b6408;
}

.panel-heading {
    margin-bottom: 20px;
}

.panel-heading h2 {
    font-size: 19px;
}

.panel-heading p {
    color: var(--muted);
    font-size: 13px;
    margin-top: 5px;
}


/* =================================
   VIDEO UPLOAD
================================= */

.upload-area {
    min-height: 250px;
    width: 100%;
    background: #f5f9ff;
    border: 2px solid transparent;
    border-radius: 13px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 30px 20px;
    cursor: pointer;
    transition: .2s;
}

.upload-area:hover,
.upload-area.dragover {
    background: #edf5ff;
    border-color: #a8cdfb;
}

.upload-icon {
    width: 65px;
    height: 65px;
    border-radius: 18px;
    background: #e0edff;
    display: grid;
    place-items: center;
    font-size: 30px;
    margin-bottom: 18px;
}

.upload-area h3 {
    font-size: 17px;
    margin-bottom: 9px;
}

.upload-area p {
    color: var(--muted);
    font-size: 13px;
    margin: 5px;
}

.browse-text {
    color: var(--primary);
    font-weight: 700;
}

#videoInput {
    display: none;
}

.file-name {
    margin-top: 15px;
    color: var(--primary-dark);
    font-size: 13px;
    font-weight: 600;
    overflow-wrap: anywhere;
}

.video-preview {
    display: none;
    width: 100%;
    max-height: 350px;
    margin-top: 20px;
    background: #101c2b;
    border-radius: 12px;
}

.primary-button {
    width: 100%;
    border: none;
    border-radius: 10px;
    padding: 15px;
    margin-top: 20px;
    background: var(--primary);
    color: white;
    font-size: 15px;
    font-weight: 700;
    cursor: pointer;
    transition: .2s;
}

.primary-button:hover {
    background: var(--primary-dark);
}

.primary-button:disabled {
    opacity: .65;
    cursor: wait;
}


/* =================================
   RESULTS
================================= */

.result-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 25px;
    box-shadow: 0 3px 12px #163b6408;
}

.result-title {
    font-size: 19px;
    margin-bottom: 20px;
}

.prediction-box {
    padding: 20px;
    border-radius: 10px;
    margin: 18px 0;
    font-size: 21px;
    font-weight: 800;
}

.fake {
    background: #fff0f0;
    color: #c43e45;
}

.real {
    background: #eaf8ef;
    color: #21834a;
}

.uncertain {
    background: #fff7e6;
    color: #a56a0a;
}

.result-row {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    padding: 15px 0;
    border-bottom: 1px solid var(--border);
    font-size: 14px;
}

.result-row span {
    color: var(--muted);
}

.result-row strong {
    text-align: right;
    overflow-wrap: anywhere;
}

.disclaimer {
    color: #8a650b;
    background: #fff8e7;
    padding: 15px;
    border-radius: 9px;
    font-size: 12px;
    line-height: 1.6;
    margin-top: 20px;
}

.empty-result {
    background: #f5f9ff;
    border-radius: 12px;
    padding: 35px 20px;
    text-align: center;
    color: var(--muted);
    line-height: 1.8;
}


/* =================================
   MODEL INFORMATION
================================= */

.info-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 15px;
}

.info-item {
    background: #f5f8fc;
    padding: 19px;
    border-radius: 10px;
}

.info-item span {
    display: block;
    color: var(--muted);
    font-size: 12px;
    margin-bottom: 8px;
}

.info-item strong {
    font-size: 15px;
    color: #1a416c;
}


/* =================================
   ERRORS AND FOOTER
================================= */

.error-box {
    background: #fff0f0;
    color: #b8323b;
    padding: 16px;
    border-radius: 10px;
    margin-top: 20px;
    line-height: 1.5;
    font-size: 14px;
}

footer {
    text-align: center;
    color: var(--muted);
    font-size: 12px;
    padding: 20px 5px;
}


/* =================================
   RESPONSIVE DESIGN
================================= */

@media(max-width: 900px) {

    .sidebar {
        width: 190px;
    }

    .main {
        margin-left: 190px;
    }

    .content {
        padding: 25px 20px;
    }

    .stats-grid {
        grid-template-columns: 1fr;
    }
}

@media(max-width: 650px) {

    .sidebar {
        position: relative;
        width: 100%;
        height: auto;
        padding: 15px;
    }

    .brand {
        padding: 5px 8px 15px;
    }

    .nav-label,
    .sidebar-bottom {
        display: none;
    }

    .nav-link {
        display: inline-flex;
        padding: 9px;
        font-size: 12px;
    }

    .main {
        margin-left: 0;
    }

    .topbar {
        height: 60px;
        padding: 0 17px;
    }

    .content {
        padding: 22px 15px;
    }

    .info-grid {
        grid-template-columns: 1fr;
    }

    .panel {
        padding: 18px;
    }

    .page-heading h1 {
        font-size: 23px;
    }
}

</style>
</head>


<body>

<!-- =================================
     SIDEBAR
================================= -->

<aside class="sidebar">

    <div class="brand">
        <div class="brand-icon">🛡️</div>
        <div>
            <h2>DeepGuard</h2>
            <small>AI VIDEO FORENSICS</small>
        </div>
    </div>

    <div class="nav-label">MAIN MENU</div>

    <a href="#" class="nav-link
       {{ 'active' if active_page == 'dashboard' else '' }}"
       data-page="dashboard">
       ▦ Dashboard
    </a>

    <a href="#" class="nav-link
       {{ 'active' if active_page == 'detector' else '' }}"
       data-page="detector">
       ▣ Detect Video
    </a>

    <a href="#" class="nav-link
       {{ 'active' if active_page == 'results' else '' }}"
       data-page="results">
       ◉ Analysis Results
    </a>

    <a href="#" class="nav-link
       {{ 'active' if active_page == 'model' else '' }}"
       data-page="model">
       ⚙ Model Information
    </a>

    <div class="sidebar-bottom">
        <strong>DeepGuard AI</strong><br>
        EfficientNet-B0 Detection<br>
        Research Demonstration
    </div>

</aside>


<!-- =================================
     MAIN AREA
================================= -->

<div class="main">

    <header class="topbar">

        <div>
            <h3 id="topTitle">Dashboard</h3>
            <small>AI Video Detection System</small>
        </div>

        <div class="status">
            <span class="status-dot"></span>
            Prediction service
        </div>

    </header>


    <main class="content">


        <!-- =================================
             PAGE 1: DASHBOARD
        ================================== -->

        <section class="page
        {{ 'active' if active_page == 'dashboard' else '' }}"
        id="dashboard">

            <div class="page-heading">
                <h1>Welcome to DeepGuard</h1>

                <p>
                    Analyze videos using an AI-powered deep learning
                    model to identify potentially manipulated
                    face content.
                </p>
            </div>


            <div class="stats-grid">

                <div class="stat-card">

                    <div class="stat-top">
                        <span>Detection Model</span>
                        <div class="stat-icon">🧠</div>
                    </div>

                    <h2>EfficientNet-B0</h2>
                    <p>Transfer learning architecture</p>

                </div>


                <div class="stat-card">

                    <div class="stat-top">
                        <span>Source Dataset</span>
                        <div class="stat-icon">🎞️</div>
                    </div>

                    <h2>30 Videos</h2>
                    <p>15 real and 15 fake source videos</p>

                </div>


                <div class="stat-card">

                    <div class="stat-top">
                        <span>Test Image Accuracy</span>
                        <div class="stat-icon">📊</div>
                    </div>

                    <h2>66.67%</h2>
                    <p>Local evaluation on 30 face crops</p>

                </div>

            </div>


            <div class="panel">

                <div class="panel-heading">
                    <h2>Project Overview</h2>
                    <p>AI-based fake video detection system</p>
                </div>

                <p style="line-height:1.9;color:#718198;font-size:14px;">
                    DeepGuard is an academic research demonstration
                    that analyzes visible faces in uploaded videos.
                    It uses an EfficientNet-B0 deep learning model
                    to produce preliminary real, fake or uncertain
                    predictions.
                </p>

                <button class="primary-button"
                        onclick="showPage('detector')">
                    Start Video Detection →
                </button>

            </div>

        </section>


        <!-- =================================
             PAGE 2: VIDEO DETECTOR
        ================================== -->

        <section class="page
        {{ 'active' if active_page == 'detector' else '' }}"
        id="detector">

            <div class="page-heading">
                <h1>Video Detection</h1>

                <p>
                    Upload a video containing a clearly visible
                    face for AI analysis.
                </p>
            </div>


            <div class="panel">

                <div class="panel-heading">
                    <h2>Upload Your Video</h2>
                    <p>
                        Select or drag and drop a video file below.
                    </p>
                </div>


                <form method="POST"
                      enctype="multipart/form-data"
                      id="uploadForm">

                    <label class="upload-area" id="dropArea">

                        <div class="upload-icon">📁</div>

                        <h3>Drag and drop your video here</h3>

                        <p>
                            or
                            <span class="browse-text">
                                browse files
                            </span>
                        </p>

                        <p>
                            Supported formats:
                            MP4, AVI, MOV, MKV
                        </p>

                        <input type="file"
                               name="video"
                               id="videoInput"
                               accept=".mp4,.avi,.mov,.mkv"
                               required>

                        <div class="file-name" id="fileName">
                            No video selected
                        </div>

                    </label>


                    <video class="video-preview"
                           id="videoPreview"
                           controls></video>


                    <button class="primary-button"
                            id="analyzeButton"
                            type="submit">

                        Analyze Video →

                    </button>

                </form>


                {% if error %}

                <div class="error-box">
                    <strong>Analysis Error</strong><br>
                    {{ error }}
                </div>

                {% endif %}

            </div>

        </section>


        <!-- =================================
             PAGE 3: ANALYSIS RESULTS
        ================================== -->

        <section class="page
        {{ 'active' if active_page == 'results' else '' }}"
        id="results">

            <div class="page-heading">
                <h1>Analysis Results</h1>

                <p>
                    Review the prediction and model scores
                    for your uploaded video.
                </p>
            </div>


            {% if result %}

            <div class="result-card">

                <h2 class="result-title">
                    Video Analysis Summary
                </h2>

                <div class="result-row">
                    <span>Uploaded video</span>
                    <strong>{{ filename }}</strong>
                </div>


                <div class="prediction-box
                    {% if result == 'LIKELY FAKE' %}fake
                    {% elif result == 'LIKELY REAL' %}real
                    {% else %}uncertain{% endif %}">

                    {{ result }}

                </div>


                {% if scores %}

                <div class="result-row">
                    <span>Frames analyzed</span>
                    <strong>{{ scores.frames }}</strong>
                </div>

                <div class="result-row">
                    <span>Average fake score</span>
                    <strong>{{ scores.fake }}</strong>
                </div>

                <div class="result-row">
                    <span>Average real score</span>
                    <strong>{{ scores.real }}</strong>
                </div>

                {% endif %}


                <div class="disclaimer">
                    Preliminary research result only.
                    Scores are model outputs, not verified
                    probabilities of authenticity.
                    Predictions can be incorrect.
                </div>

                <button class="primary-button"
                        onclick="showPage('detector')">

                    Analyze Another Video →

                </button>

            </div>

            {% else %}

            <div class="empty-result">

                <h2>No Analysis Available</h2>

                <p>
                    Upload a video first to view its
                    prediction and analysis scores.
                </p>

                <button class="primary-button"
                        onclick="showPage('detector')">

                    Go to Video Detection →

                </button>

            </div>

            {% endif %}

        </section>


        <!-- =================================
             PAGE 4: MODEL INFORMATION
        ================================== -->

        <section class="page
        {{ 'active' if active_page == 'model' else '' }}"
        id="model">

            <div class="page-heading">

                <h1>Model Information</h1>

                <p>
                    Technical information about the
                    AI-based video detection system.
                </p>

            </div>


            <div class="panel">

                <div class="panel-heading">
                    <h2>Deep Learning Architecture</h2>
                    <p>Model configuration and technologies</p>
                </div>


                <div class="info-grid">

                    <div class="info-item">
                        <span>Architecture</span>
                        <strong>EfficientNet-B0</strong>
                    </div>

                    <div class="info-item">
                        <span>Deep Learning Framework</span>
                        <strong>PyTorch</strong>
                    </div>

                    <div class="info-item">
                        <span>Optimizer</span>
                        <strong>Adam</strong>
                    </div>

                    <div class="info-item">
                        <span>Loss Function</span>
                        <strong>CrossEntropyLoss</strong>
                    </div>

                    <div class="info-item">
                        <span>Experiment Tracking</span>
                        <strong>MLflow</strong>
                    </div>

                    <div class="info-item">
                        <span>Face Detection</span>
                        <strong>OpenCV Haar Cascade</strong>
                    </div>

                    <div class="info-item">
                        <span>Prediction Classes</span>
                        <strong>Real / Fake</strong>
                    </div>

                    <div class="info-item">
                        <span>Final Video Decision</span>
                        <strong>Real / Fake / Uncertain</strong>
                    </div>

                    <div class="info-item">
                        <span>Video Frame Sampling</span>
                        <strong>Up to 20 frames</strong>
                    </div>

                    <div class="info-item">
                        <span>Backend</span>
                        <strong>Python Flask</strong>
                    </div>

                </div>

            </div>


            <div class="panel">

                <div class="panel-heading">
                    <h2>How the System Works</h2>
                    <p>Video processing workflow</p>
                </div>

                <p style="line-height:2;color:#718198;font-size:14px;">

                    <strong>Step 1:</strong>
                    User uploads a video.<br>

                    <strong>Step 2:</strong>
                    OpenCV reads video frames.<br>

                    <strong>Step 3:</strong>
                    Haar Cascade detects visible faces.<br>

                    <strong>Step 4:</strong>
                    EfficientNet-B0 analyzes face images.<br>

                    <strong>Step 5:</strong>
                    Frame scores are averaged.<br>

                    <strong>Step 6:</strong>
                    The system displays a preliminary
                    video-level decision.

                </p>

            </div>

        </section>


        <footer>
            DeepGuard AI | AI-Based Fake Video Detection System<br>
            Academic Research Demonstration
        </footer>

    </main>

</div>


<!-- =================================
     JAVASCRIPT
================================= -->

<script>

const navLinks = document.querySelectorAll(".nav-link");
const pages = document.querySelectorAll(".page");
const topTitle = document.getElementById("topTitle");


const pageTitles = {
    dashboard: "Dashboard",
    detector: "Detect Video",
    results: "Analysis Results",
    model: "Model Information"
};


// =================================
// PAGE NAVIGATION
// =================================

function showPage(pageName) {

    pages.forEach(page => {
        page.classList.remove("active");
    });

    navLinks.forEach(link => {
        link.classList.remove("active");
    });

    const selectedPage =
        document.getElementById(pageName);

    if (selectedPage) {
        selectedPage.classList.add("active");
    }

    const selectedLink = document.querySelector(
        `.nav-link[data-page="${pageName}"]`
    );

    if (selectedLink) {
        selectedLink.classList.add("active");
    }

    topTitle.textContent =
        pageTitles[pageName] || "Dashboard";

    window.scrollTo({
        top: 0,
        behavior: "smooth"
    });

}


// Sidebar clicks

navLinks.forEach(link => {

    link.addEventListener("click", function(event) {

        event.preventDefault();

        showPage(this.dataset.page);

    });

});


// =================================
// VIDEO UPLOAD AND PREVIEW
// =================================

const input = document.getElementById("videoInput");
const dropArea = document.getElementById("dropArea");
const fileName = document.getElementById("fileName");
const preview = document.getElementById("videoPreview");
const form = document.getElementById("uploadForm");
const button = document.getElementById("analyzeButton");

let previewURL = null;


function showFile(file) {

    if (!file) return;

    const allowed = [
        ".mp4",
        ".avi",
        ".mov",
        ".mkv"
    ];

    const extension =
        "." + file.name.split(".").pop().toLowerCase();

    if (!allowed.includes(extension)) {

        fileName.textContent =
            "Unsupported file format";

        preview.style.display = "none";

        input.value = "";

        return;
    }

    fileName.textContent =
        "Selected: " + file.name;

    if (previewURL) {
        URL.revokeObjectURL(previewURL);
    }

    previewURL = URL.createObjectURL(file);

    preview.src = previewURL;

    preview.style.display = "block";

}


// Browse files

input.addEventListener("change", function() {

    showFile(this.files[0]);

});


// Drag over

dropArea.addEventListener("dragover", function(event) {

    event.preventDefault();

    dropArea.classList.add("dragover");

});


// Drag leave

dropArea.addEventListener("dragleave", function() {

    dropArea.classList.remove("dragover");

});


// Drop video

dropArea.addEventListener("drop", function(event) {

    event.preventDefault();

    dropArea.classList.remove("dragover");

    const files = event.dataTransfer.files;

    if (files.length > 0) {

        input.files = files;

        showFile(files[0]);

    }

});


// Submit form

form.addEventListener("submit", function(event) {

    if (!input.files.length) {

        event.preventDefault();

        alert("Please select a video first.");

        return;

    }

    button.disabled = true;

    button.textContent =
        "Analyzing video... Please wait";

});

</script>

</body>
</html>
"""


# ==========================================
# 3. RENDER PAGE HELPER
# ==========================================

def render_page(
    active_page="dashboard",
    error=None,
    filename=None,
    result=None,
    scores=None
):

    return render_template_string(
        HTML,
        active_page=active_page,
        error=error,
        filename=filename,
        result=result,
        scores=scores
    )


# ==========================================
# 4. FLASK HOME ROUTE
# ==========================================

@app.route("/", methods=["GET", "POST"])
def home():

    if request.method == "GET":

        return render_page(
            active_page="dashboard"
        )

    uploaded = request.files.get("video")

    if not uploaded or not uploaded.filename:

        return render_page(
            active_page="detector",
            error="Please select a video file."
        )

    filename = Path(uploaded.filename).name
    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:

        return render_page(
            active_page="detector",
            error="Unsupported format. Upload MP4, AVI, MOV or MKV."
        )

    saved_path = UPLOAD_DIR / (
        f"{uuid.uuid4().hex}{extension}"
    )

    try:

        uploaded.save(saved_path)

        completed = subprocess.run(
            [
                sys.executable,
                str(PREDICT_SCRIPT),
                str(saved_path)
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            cwd=str(PROJECT_DIR)
        )

        if completed.returncode != 0:

            app.logger.error(
                "Prediction error: %s",
                completed.stderr
            )

            return render_page(
                active_page="detector",
                error="Video analysis failed. Check the VS Code terminal."
            )

        output = completed.stdout

        match = re.search(
    r"Preliminary result:\s*(LIKELY FAKE|LIKELY REAL|UNCERTAIN)",
    output
)

        if not match:

            return render_page(
                active_page="detector",
                error=(
                    "No usable prediction. Try a shorter video "
                    "with a clearly visible face."
                )
            )

        scores_match = re.search(
    r"Frames analyzed:\s*(\d+).*?"
    r"Average fake score:\s*([\d.]+%).*?"
    r"Average real score:\s*([\d.]+%)",
    output,
    re.S
)

        scores = None

        if scores_match:

            scores = {
                "frames": scores_match.group(1),
                "fake": scores_match.group(2),
                "real": scores_match.group(3)
            }

        return render_page(
            active_page="results",
            filename=filename,
            result=match.group(1),
            scores=scores
        )

    except subprocess.TimeoutExpired:

        return render_page(
            active_page="detector",
            error="Analysis took too long. Please try a shorter video."
        )

    except Exception:

        app.logger.exception(
            "Video prediction failed"
        )

        return render_page(
            active_page="detector",
            error="An unexpected error occurred during analysis."
        )

    finally:

        if saved_path.exists():
            saved_path.unlink()


# ==========================================
# 5. FILE SIZE ERROR
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    return render_page(
        active_page="detector",
        error="Video is too large. Maximum upload size is 200 MB."
    ), 413


# ==========================================
# 6. START FLASK SERVER
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=False,
        host="127.0.0.1",
        port=5000
    )
