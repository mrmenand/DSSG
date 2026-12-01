import json
import os
from typing import List, Tuple

from PIL import Image
from torch.utils.data import Dataset, DataLoader

from utils.dset_loader import get_transform
from utils.dset_loader_uft import FileListDataset

# ===== 数据集注册表机制 =====
DATASET_REGISTRY = {}


def register_dataset(name):
    """装饰器：自动注册数据集类到全局字典"""

    def decorator(cls):
        DATASET_REGISTRY[name.lower()] = cls
        return cls

    return decorator


# ======== 工具函数 ========
def pil_loader(path):
    with open(path, "rb") as f:
        img = Image.open(f)
        return img.convert("RGB")


# ======== 文件列表数据集（带 Caption） ========
class FileListCaptionDataset(Dataset):
    """支持 caption 的文件列表数据集"""

    def __init__(self, image_list, label_list, caption_list=None, transform=None, target_transform=None):
        self.image_list = image_list
        self.label_list = label_list
        self.caption_list = caption_list or [""] * len(image_list)  # ✅ 若无 caption，用空字符串占位
        self.transform = transform
        self.target_transform = target_transform

    def __getitem__(self, index):
        image_path = self.image_list[index]
        image = pil_loader(image_path)
        target = self.label_list[index]
        caption = self.caption_list[index]

        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            target = self.target_transform(target)

        return image, target, caption  # ✅ 多返回 caption

    def __len__(self):
        return len(self.image_list)


def get_dataset_by_name(args):
    dset_name = args.dset_name.lower()
    if dset_name not in DATASET_REGISTRY:
        raise ValueError(f"❌ Unknown dataset: {dset_name}. Available: {list(DATASET_REGISTRY.keys())}")
    return DATASET_REGISTRY[dset_name](args)


# ======== 通用加载函数（带 Caption） ========
def get_dset_dloader_with_caption_list(args):
    """根据数据集信息创建 DataLoader，支持 caption"""
    transform_train, transform_test = get_transform()
    dset_loader = get_dataset_by_name(args)

    train_dataset = FileListCaptionDataset(dset_loader.img_list_train, dset_loader.label_list_train,
                                           caption_list=dset_loader.caption_list_train, transform=transform_train, )

    # test_dataset = FileListCaptionDataset(dset_loader.img_list_test, dset_loader.label_list_test,
    #                                       caption_list=dset_loader.caption_list_test, transform=transform_test, )
    test_dataset = FileListDataset(dset_loader.img_list_test, dset_loader.label_list_test, transform=transform_test)

    target_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                               pin_memory=True, drop_last=True, )

    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                             pin_memory=True, )

    # 记录类名、模板
    args.classnames = dset_loader.class_names
    args.num_class = len(dset_loader.class_names)
    args.templates = dset_loader.templates

    return target_loader, test_loader


# ======== 通用数据集基类（带 Caption） ========
class BaseCaptionDataset(Dataset):
    """基础数据集类：支持 caption"""

    def __init__(self, args):
        self.args = args
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = None
        self.split_path = None
        self.img_list_train, self.label_list_train, self.caption_list_train = [], [], []
        self.img_list_test, self.label_list_test, self.caption_list_test = [], [], []
        self.class_names = []
        self.templates = "a photo of a {}"

    def load_data(self):
        (train_data, test_data, self.class_names) = self.load_and_process_caption_data(self.split_path, self.image_dir)

        (self.img_list_train, self.label_list_train, self.caption_list_train) = train_data
        (self.img_list_test, self.label_list_test, self.caption_list_test) = test_data

    def load_and_process_caption_data(self, split_path: str, image_dir: str) -> Tuple[
        List[str], List[int], List[str], List[str], List[int], List[str], List[str]]:
        """从 JSON 文件加载数据（支持带 caption）"""
        if not os.path.exists(split_path):
            raise FileNotFoundError(f"❌ Split file not found: {split_path}")

        with open(split_path, "r") as f:
            data_split = json.load(f)

        data_train = data_split["train"] + data_split["val"]
        data_test = data_split["test"]

        idx_to_class_name = {}
        img_list_train, label_list_train, caption_list_train = [], [], []
        img_list_test, label_list_test, caption_list_test = [], [], []

        # ======= Train =======
        for entry in data_train:
            image_path, class_id, class_name, caption = entry

            img_list_train.append(os.path.join(image_dir, image_path))
            label_list_train.append(int(class_id))
            caption_list_train.append(caption)
            idx_to_class_name[int(class_id)] = class_name

        # ======= Test =======
        for entry in data_test:
            image_path, class_id, class_name, caption = entry
            img_list_test.append(os.path.join(image_dir, image_path))
            label_list_test.append(int(class_id))
            caption_list_test.append(caption)
            idx_to_class_name[int(class_id)] = class_name

        sorted_class_names = [class_name for _, class_name in sorted(idx_to_class_name.items())]

        return (img_list_train, label_list_train, caption_list_train), (
        img_list_test, label_list_test, caption_list_test), sorted_class_names

    def __len__(self):
        return len(self.img_list_train) + len(self.img_list_test)

@register_dataset("caltech101")
class Caltech101(BaseCaptionDataset):
    def __init__(self, args):
        super().__init__(args)
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = os.path.join(self.dataset_dir, "101_ObjectCategories")
        self.split_path = os.path.join(self.dataset_dir, "split_zhou_Caltech101_caption.json")
        self.load_data()


@register_dataset("dtd")
class DTD(BaseCaptionDataset):
    def __init__(self, args):
        super().__init__(args)
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = os.path.join(self.dataset_dir, "images")
        self.split_path = os.path.join(self.dataset_dir, "split_zhou_DescribableTextures_caption.json")
        self.load_data()
        self.templates = "{} texture"


@register_dataset("esat")
class ESAT(BaseCaptionDataset):
    def __init__(self, args):
        super().__init__(args)
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = os.path.join(self.dataset_dir, "2750")
        self.split_path = os.path.join(self.dataset_dir, "split_zhou_EuroSAT_caption.json")
        self.load_data()
        # self.templates = [lambda c: f"a centered satellite photo of {c}"]


@register_dataset("flower102")
class Flower102(BaseCaptionDataset):
    def __init__(self, args):
        super().__init__(args)
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = os.path.join(self.dataset_dir, "jpg")
        self.split_path = os.path.join(self.dataset_dir, "split_zhou_OxfordFlowers_caption.json")
        self.load_data()
        self.templates = "a photo of a {}, a type of flower"


@register_dataset("food101")
class Food101(BaseCaptionDataset):
    def __init__(self, args):
        super().__init__(args)
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = os.path.join(self.dataset_dir, "images")
        self.split_path = os.path.join(self.dataset_dir, "split_zhou_Food101_caption.json")
        self.load_data()
        self.templates = "a photo of a {}, a type of food"


@register_dataset("oxpets")
class OxPets(BaseCaptionDataset):
    def __init__(self, args):
        super().__init__(args)
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = os.path.join(self.dataset_dir, "images")
        self.split_path = os.path.join(self.dataset_dir, "split_zhou_OxfordPets_caption.json")
        self.load_data()
        # self.templates = [lambda c: f"a photo of a {c}, a type of pet."]


@register_dataset("sun397")
class SUN397(BaseCaptionDataset):
    def __init__(self, args):
        super().__init__(args)
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = self.dataset_dir
        self.split_path = os.path.join(self.dataset_dir, "split_zhou_SUN397_caption.json")
        self.load_data()


@register_dataset("ucf101")
class UCF101(BaseCaptionDataset):
    def __init__(self, args):
        super().__init__(args)
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = os.path.join(self.dataset_dir, "UCF-101-midframes")
        self.split_path = os.path.join(self.dataset_dir, "split_zhou_UCF101_caption.json")
        self.load_data()
        self.templates = "a photo of a person doing {}"


@register_dataset("stcars")
class StCars(BaseCaptionDataset):
    def __init__(self, args):
        super().__init__(args)
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = self.dataset_dir
        self.split_path = os.path.join(self.dataset_dir, "split_zhou_StanfordCars_caption.json")
        self.load_data()


