# ============================================================
# FULL MULTI CLASS 3D RECONSTRUCTION
# ============================================================

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

import torchvision.transforms as T
import torchvision.models as models

import numpy as np
import plotly.graph_objects as go

from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage import measure

# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMG_SIZE = 224
ISO_LEVEL = 0.35

# ============================================================
# ENCODER
# ============================================================

class Encoder(nn.Module):

    def __init__(self):

        super().__init__()

        resnet = models.resnet50(weights=None)

        self.backbone = nn.Sequential(
            *list(resnet.children())[:-2]
        )

        self.pool = nn.AdaptiveAvgPool2d((1,1))

        self.fc = nn.Linear(2048, 512)

    def forward(self, x):

        x = self.backbone(x)

        x = self.pool(x)

        x = x.view(x.size(0), -1)

        return self.fc(x)

# ============================================================
# DECODER
# ============================================================

class VoxelDecoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.fc = nn.Sequential(

            nn.Linear(512, 1024),

            nn.ReLU(),

            nn.Linear(1024, 4*4*4*256),

            nn.ReLU()
        )

        self.dec1 = nn.ConvTranspose3d(
            256, 128, 4, 2, 1
        )

        self.dec2 = nn.ConvTranspose3d(
            128, 64, 4, 2, 1
        )

        self.dec3 = nn.ConvTranspose3d(
            64, 32, 4, 2, 1
        )

        self.dec4 = nn.ConvTranspose3d(
            32, 16, 4, 2, 1
        )

        self.out = nn.Conv3d(
            16, 1, 1
        )

        self.bn1 = nn.BatchNorm3d(128)
        self.bn2 = nn.BatchNorm3d(64)
        self.bn3 = nn.BatchNorm3d(32)
        self.bn4 = nn.BatchNorm3d(16)

    def forward(self, x):

        x = self.fc(x)

        x = x.view(-1, 256, 4, 4, 4)

        x = F.relu(self.bn1(self.dec1(x)))

        x = F.relu(self.bn2(self.dec2(x)))

        x = F.relu(self.bn3(self.dec3(x)))

        x = F.relu(self.bn4(self.dec4(x)))

        x = self.out(x)

        return torch.sigmoid(x)

# ============================================================
# FULL MODEL
# ============================================================

class Model(nn.Module):

    def __init__(self):

        super().__init__()

        self.enc = Encoder()

        self.dec = VoxelDecoder()

    def forward(self, x):

        return self.dec(self.enc(x))

# ============================================================
# MODEL STORAGE
# ============================================================

models_dict = {}

# ============================================================
# LOAD MODEL FUNCTION
# ============================================================

def load_model(category, path):

    try:

        if os.path.exists(path):

            model = Model().to(DEVICE)

            checkpoint = torch.load(
                path,
                map_location=DEVICE
            )

            model.load_state_dict(checkpoint)

            model.eval()

            models_dict[category] = model

            print(f"✅ {category.upper()} model loaded")

        else:

            print(f"⚠️ {category.upper()} model not found")

    except Exception as e:

        print(f"❌ {category.upper()} model failed:", e)

# ============================================================
# LOAD ALL MODELS
# ============================================================

load_model(
    "chair",
    "best_resnet3d_unet_chair.pth"
)

load_model(
    "sofa",
    "best_resnet3d_unet.pth"
)

load_model(
    "table",
    "best_resnet3d_unet_table.pth"
)

load_model(
    "bed",
    "best_resnet3d_unet_bed.pth"
)

# ============================================================
# TRANSFORM
# ============================================================

transform = T.Compose([

    T.Resize((IMG_SIZE, IMG_SIZE)),

    T.ToTensor()
])

# ============================================================
# RECONSTRUCTION FUNCTION
# ============================================================

def reconstruct_3d(image_path, category):

    if category not in models_dict:

        print(f"❌ No reconstruction model for {category}")

        return None

    model = models_dict[category]

    img = Image.open(image_path).convert("RGB")

    img = transform(img)

    img = img.unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        voxel = model(img)[0, 0].cpu().numpy()

    voxel = np.clip(voxel, 0, 1)

    voxel = gaussian_filter(
        voxel,
        sigma=0.3
    )

    verts, faces, normals, values = measure.marching_cubes(
        voxel,
        level=ISO_LEVEL
    )

    x, y, z = verts.T

    i, j, k = faces.T

    fig = go.Figure(data=[

        go.Mesh3d(

            x=x,
            y=y,
            z=z,

            i=i,
            j=j,
            k=k,

            opacity=0.85,

            color="cyan"
        )

    ])

    fig.update_layout(

        title=f"3D Reconstruction - {category.upper()}",

        scene=dict(

            xaxis_visible=False,

            yaxis_visible=False,

            zaxis_visible=False
        ),

        paper_bgcolor="#111111",

        plot_bgcolor="#111111",

        font=dict(color="white")
    )

    output_path = "static/output/reconstruction.html"

    fig.write_html(output_path)

    print(f"✅ {category.upper()} reconstruction saved")

    return output_path