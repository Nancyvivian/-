import albumentations as A

transform = A.Compose(
    [
        A.RandomBrightnessContrast(p=0.5),
        A.HueSaturationValue(p=0.3),
        A.CLAHE(p=0.3),

        A.GaussNoise(p=0.3),
        A.ISONoise(p=0.2),

        A.RandomShadow(p=0.2),
        A.RandomFog(p=0.2),
    ],
    bbox_params=A.BboxParams(
        format='yolo',
        label_fields=['class_labels'],
        clip=True,
        min_visibility=0.2
    )
)