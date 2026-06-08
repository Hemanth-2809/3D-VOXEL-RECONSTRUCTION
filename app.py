# ============================================================
# PIX3D AI SYSTEM
# FULL MULTI-CLASS 3D RECONSTRUCTION
# ============================================================

import os

from flask import (
    Flask,
    render_template,
    request
)

import torch
import torch.nn as nn

import torchvision.transforms as T
import torchvision.models as models

from PIL import Image

from reconstruction import reconstruct_3d

# ============================================================
# CONFIG
# ============================================================

IMG_SIZE = 224

CLASSIFIER_PATH = "classifier.pth"

UPLOAD_FOLDER = "static/uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

os.makedirs("static/output", exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("🚀 Device:", DEVICE)

# ============================================================
# CATEGORIES
# ============================================================

CATEGORIES = [
    "chair",
    "sofa",
    "table",
    "bed"
]

# ============================================================
# FLASK APP
# ============================================================

app = Flask(__name__)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ============================================================
# CLASSIFIER MODEL
# ============================================================

class ClassifierModel(nn.Module):

    def __init__(self):

        super().__init__()

        resnet = models.resnet18(weights=None)

        self.backbone = nn.Sequential(
            *list(resnet.children())[:-1]
        )

        self.fc = nn.Linear(
            512,
            len(CATEGORIES)
        )

    def forward(self, x):

        x = self.backbone(x)

        x = x.view(x.size(0), -1)

        x = self.fc(x)

        return x

# ============================================================
# LOAD CLASSIFIER
# ============================================================

classifier = ClassifierModel().to(DEVICE)

classifier.load_state_dict(
    torch.load(
        CLASSIFIER_PATH,
        map_location=DEVICE
    )
)

classifier.eval()

print("✅ Classifier Loaded")

# ============================================================
# IMAGE TRANSFORM
# ============================================================

transform = T.Compose([

    T.Resize((IMG_SIZE, IMG_SIZE)),

    T.ToTensor()
])

# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_image(image_path):

    image = Image.open(image_path).convert("RGB")

    img = transform(image)

    img = img.unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        logits = classifier(img)

        probs = torch.softmax(logits, dim=1)

        confidence, pred_class = torch.max(
            probs,
            dim=1
        )

        predicted_category = CATEGORIES[
            pred_class.item()
        ]

        confidence = round(
            confidence.item() * 100,
            2
        )

    return predicted_category, confidence

# ============================================================
# HOME ROUTE
# ============================================================

@app.route('/', methods=['GET', 'POST'])

def index():

    prediction = None
    confidence = None
    image_path = None
    reconstruction_available = False

    if request.method == 'POST':

        if 'file' not in request.files:

            return render_template('index.html')

        file = request.files['file']

        if file.filename == '':

            return render_template('index.html')

        # ====================================================
        # SAVE IMAGE
        # ====================================================

        filename = file.filename

        save_path = os.path.join(
            app.config['UPLOAD_FOLDER'],
            filename
        )

        file.save(save_path)

        # ====================================================
        # CLASSIFICATION
        # ====================================================

        prediction, confidence = predict_image(
            save_path
        )

        image_path = filename

        # ====================================================
        # RECONSTRUCTION
        # ====================================================

        output = reconstruct_3d(
            save_path,
            prediction
        )

        if output is not None:

            reconstruction_available = True

    return render_template(

        'index.html',

        prediction=prediction,

        confidence=confidence,

        image_path=image_path,

        reconstruction_available=reconstruction_available
    )

# ============================================================
# VIEWER PAGE
# ============================================================

@app.route('/viewer')

def viewer():

    return render_template(
        'viewer.html'
    )

# ============================================================
# RUN APP
# ============================================================

if __name__ == '__main__':

    app.run(

        debug=True,

        host='0.0.0.0',

        port=5000
    )