import torch

torch.load(
    "best_resnet3d_unet_bed.pth",
    map_location="cpu"
)

print("Loaded")