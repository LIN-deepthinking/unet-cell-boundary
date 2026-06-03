import albumentations as A

# ISBI 2012 数据集实际统计值
MEAN = [0.4948]
STD  = [0.1726]


def train_transform():
    return A.Compose([
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ElasticTransform(alpha=40, sigma=15, p=0.5),
        A.Normalize(mean=MEAN, std=STD),
    ])


def val_transform():
    return A.Compose([
        A.Normalize(mean=MEAN, std=STD),
    ])
