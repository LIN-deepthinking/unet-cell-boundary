import torch
from torch.utils.data import Dataset, DataLoader
import tifffile
import numpy as np

class MyDataset(Dataset):
    def __init__(self,images_path,labels_path,transform=None):
        super(MyDataset,self).__init__()
        self.images = tifffile.imread(images_path)
        self.labels = tifffile.imread(labels_path)
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]

        image = image.astype(np.float32)/255.0
        label = (label >0).astype(np.float32)

        if self.transform:
            aug = self.transform(image=image, mask=label)
            image = aug["image"]
            label = aug["mask"]

        image = np.expand_dims(image, axis=0)
        label = np.expand_dims(label, axis=0)

        return torch.from_numpy(image), torch.from_numpy(label)


def create_dataloaders(image_path, label_path, batch_size=4, val_split=0.2,
                       train_transform=None, val_transform=None, num_workers=0):
    from torch.utils.data import Subset

    n_samples = len(tifffile.imread(image_path))
    indices = torch.randperm(n_samples).tolist()

    val_size = int(n_samples * val_split)
    train_idx = indices[val_size:]
    val_idx = indices[:val_size]

    train_set = Subset(MyDataset(image_path, label_path, transform=train_transform), train_idx)
    val_set   = Subset(MyDataset(image_path, label_path, transform=val_transform),   val_idx)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader   = DataLoader(val_set,   batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader


