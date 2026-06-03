import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.optim as optim
from tqdm import tqdm
from src.models import UNet, BCEDiceLoss
from src.data import create_dataloaders
from src.data import train_transform, val_transform

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet(in_channels=1,base_channels=64,out_channels=1).to(device)

image_path = "data/raw/train-volume.tif"
label_path = "data/raw/train-labels.tif"

train_loader, val_loader = create_dataloaders(
    image_path=image_path,
    label_path=label_path,
    batch_size=4,
    train_transform=train_transform(),
    val_transform=val_transform(),
    val_split=0.2,
)

criterion = BCEDiceLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

num_epoch = 300
patience = 30
best_val_loss = float("inf")
no_improve = 0
save_dir = "checkpoints"
os.makedirs(save_dir, exist_ok=True)

for epoch in range(num_epoch):
    # ===== 训练 =====
    model.train()
    train_loss = 0.0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epoch} [Train]")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        preds = model(images)
        loss = criterion(preds, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    train_loss /= len(train_loader)

    # ===== 验证 =====
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epoch} [Val]")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            preds = model(images)
            loss = criterion(preds, labels)
            val_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    val_loss /= len(val_loader)

    tqdm.write(f"Epoch {epoch+1}/{num_epoch} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    # 保存最佳模型 + 早停
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        no_improve = 0
        torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pth"))
        tqdm.write(f"  -> saved best model (val_loss: {best_val_loss:.4f})")
    else:
        no_improve += 1
        if no_improve >= patience:
            tqdm.write(f"Early stopping at epoch {epoch+1}, best val_loss: {best_val_loss:.4f}")
            break







