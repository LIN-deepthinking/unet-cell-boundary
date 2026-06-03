import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import tifffile
import matplotlib.pyplot as plt

from src.models import UNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = "/tmp/pycharm_project_610/checkpoints/best_model.pth"
image_path = "/tmp/pycharm_project_610/data/raw/test-volume.tif"
label_path = "/tmp/pycharm_project_610/data/raw/test-labels.tif"
save_fig = "prediction.png"

model = UNet(in_channels=1,base_channels=64,out_channels=1).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

images = tifffile.imread(image_path)
labels = tifffile.imread(label_path)

idx = np.random.randint(0,len(images))
image = images[idx].astype(np.float32) / 255.0
image = (image - 0.4948) / 0.1726   # 跟训练时一样的归一化
label = (labels[idx] > 0).astype(np.float32)


image_tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).to(device)

with torch.no_grad():
    pred = model(image_tensor)
    pred = torch.sigmoid(pred)
    pred = pred.cpu().squeeze().numpy()


pred_binary = (pred > 0.3).astype(np.float32)

# ---- 可视化 ----
fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))

axes[0].imshow(image, cmap="gray")
axes[0].set_title("Original")

axes[1].imshow(label, cmap="gray")
axes[1].set_title("Ground Truth")

axes[2].imshow(pred, cmap="gray", vmin=0, vmax=1)
axes[2].set_title("Prediction")

axes[3].imshow(image, cmap="gray")
axes[3].imshow(pred_binary, cmap="Reds", alpha=0.4)
axes[3].set_title("Overlay")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig(save_fig, dpi=150)
print(f"Saved: {save_fig}")







