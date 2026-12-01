import json
import os
from typing import List, Tuple

from PIL import Image
from torch.utils.data import Dataset, DataLoader

from utils.dset_loader import get_transform

# ===== 数据集注册表机制 =====
DATASET_REGISTRY = {}


def register_dataset(name):
    """装饰器：自动注册数据集类到全局字典"""

    def decorator(cls):
        DATASET_REGISTRY[name.lower()] = cls
        return cls

    return decorator


def pil_loader(image_path):
    with open(image_path, 'rb') as f:
        with Image.open(f) as img:
            return img.convert("RGB")


class FileListDataset(Dataset):
    def __init__(self, image_list, label_list, transform=None, target_transform=None):
        self.image_list = image_list
        self.label_list = label_list
        self.transform = transform
        self.target_transform = target_transform

    def __getitem__(self, index):
        image_path = self.image_list[index]
        image = pil_loader(image_path)
        target = self.label_list[index]

        if self.transform:
            image = self.transform(image)

        if self.target_transform:
            target = self.target_transform(target)

        return image, target

    def __len__(self):
        return len(self.image_list)


def get_dataset_by_name(args):
    dset_name = args.dset_name.lower()
    if dset_name not in DATASET_REGISTRY:
        raise ValueError(f"❌ Unknown dataset: {dset_name}. Available: {list(DATASET_REGISTRY.keys())}")
    return DATASET_REGISTRY[dset_name](args)


def get_dset_dloader_with_list(args):
    transform_train, transform_test = get_transform()
    dset_loader = get_dataset_by_name(args)

    train_dataset = FileListDataset(dset_loader.img_list_train, dset_loader.label_list_train, transform=transform_train)
    test_dataset = FileListDataset(dset_loader.img_list_test, dset_loader.label_list_test, transform=transform_test)
    target_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                               pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                             pin_memory=True)

    class_names = dset_loader.class_names
    args.classnames = class_names
    args.num_class = len(class_names)
    args.templates = dset_loader.templates
    return target_loader, test_loader


class BaseDataset(Dataset):
    def __init__(self, args):
        self.args = args
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = None  # 由子类定义
        self.split_path = None  # 由子类定义
        self.img_list_train = []
        self.img_list_test = []
        self.label_list_train = []
        self.label_list_test = []
        self.class_names = []
        self.templates = "a photo of a {}"
        # self.templates = "an image of a {}"

    def load_data(self):
        """通用加载入口，由子类调用"""
        (self.img_list_train, self.label_list_train, self.img_list_test, self.label_list_test,
         self.class_names,) = self.load_and_process_data(self.split_path, self.image_dir)

    def load_and_process_data(self, split_path: str, image_dir: str) -> Tuple[
        List[str], List[int], List[str], List[int], List[str]]:
        """读取 split JSON 文件并返回图像路径、标签及类别名"""
        if not os.path.exists(split_path):
            raise FileNotFoundError(f"❌ Split file not found: {split_path}")

        with open(split_path, "r") as f:
            data_split = json.load(f)

        # 校验字段
        if not all(k in data_split for k in ["train", "val", "test"]):
            raise KeyError("Split file must contain 'train', 'val', and 'test' keys.")

        # 合并 train + val
        data_train = data_split["train"] + data_split["val"]
        data_test = data_split["test"]

        # 初始化容器
        idx_to_class_name = {}
        img_list_train, label_list_train = [], []
        img_list_test, label_list_test = [], []

        # 处理训练集
        for image_path, class_id, class_name in data_train:
            img_list_train.append(os.path.join(image_dir, image_path))
            label_list_train.append(int(class_id))
            idx_to_class_name[int(class_id)] = class_name

        # 处理测试集
        for image_path, class_id, class_name in data_test:
            img_list_test.append(os.path.join(image_dir, image_path))
            label_list_test.append(int(class_id))
            idx_to_class_name[int(class_id)] = class_name

        # 排序 class names（按 class_id 升序）
        sorted_class_names = [class_name for _, class_name in sorted(idx_to_class_name.items())]

        return (img_list_train, label_list_train, img_list_test, label_list_test, sorted_class_names,)

    def __len__(self):
        """返回总样本数"""
        return len(self.img_list_train) + len(self.img_list_test)


@register_dataset("caltech101")
class Caltech101(BaseDataset):
    def __init__(self, args):
        super().__init__(args)
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = os.path.join(self.dataset_dir, "101_ObjectCategories")
        self.split_path = os.path.join(self.dataset_dir, "split_zhou_Caltech101.json")
        self.load_data()


@register_dataset("dtd")
class DTD(BaseDataset):
    def __init__(self, args):
        super().__init__(args)
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = os.path.join(self.dataset_dir, "images")
        self.split_path = os.path.join(self.dataset_dir, "split_zhou_DescribableTextures.json")
        self.load_data()
        self.templates = "{} texture"


@register_dataset("esat")
class ESAT(BaseDataset):
    def __init__(self, args):
        super().__init__(args)
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = os.path.join(self.dataset_dir, "2750")
        self.split_path = os.path.join(self.dataset_dir, "split_zhou_EuroSAT.json")
        self.load_data()
        # self.templates = [
        #     lambda c: f"a centered satellite photo of {c}",
        # ]

@register_dataset("flower102")
class Flower102(BaseDataset):
    def __init__(self, args):
        super().__init__(args)
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = os.path.join(self.dataset_dir, "jpg")
        self.split_path = os.path.join(self.dataset_dir, "split_zhou_OxfordFlowers.json")
        self.load_data()
        self.templates = "a photo of a {}, a type of flower"



@register_dataset("food101")
class Food101(BaseDataset):
    def __init__(self, args):
        super().__init__(args)
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = os.path.join(self.dataset_dir, "images")
        self.split_path = os.path.join(self.dataset_dir, "split_zhou_Food101.json")
        self.load_data()
        self.templates = "a photo of a {}, a type of food"



@register_dataset("oxpets")
class OxPets(BaseDataset):
    def __init__(self, args):
        super().__init__(args)
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = os.path.join(self.dataset_dir, "images")
        self.split_path = os.path.join(self.dataset_dir, "split_zhou_OxfordPets.json")
        self.load_data()
        # self.templates = [
        #     lambda c: f"a photo of a {c}, a type of pet.",
        # ]

@register_dataset("sun397")
class SUN397(BaseDataset):
    def __init__(self, args):
        super().__init__(args)
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = self.dataset_dir
        self.split_path = os.path.join(self.dataset_dir, "split_zhou_SUN397.json")
        self.load_data()


@register_dataset("ucf101")
class UCF101(BaseDataset):
    def __init__(self, args):
        super().__init__(args)
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = os.path.join(self.dataset_dir, "UCF-101-midframes")
        self.split_path = os.path.join(self.dataset_dir, "split_zhou_UCF101.json")
        self.load_data()
        self.templates = "a photo of a person doing {}"




@register_dataset("stcars")
class StCars(BaseDataset):
    def __init__(self, args):
        super().__init__(args)
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = self.dataset_dir
        self.split_path = os.path.join(self.dataset_dir, "split_zhou_StanfordCars.json")
        self.load_data()

@register_dataset("fgvca")
class FGVCA(BaseDataset):
    def __init__(self, args):
        super().__init__(args)
        self.dataset_dir = os.path.join(args.data_dir, args.dset_name)
        self.image_dir = os.path.join(self.dataset_dir, "images")
        self.class_names = []
        self.cname2lab = {}
        self.img_list_train, self.label_list_train = [], []
        self.img_list_test, self.label_list_test = [], []
        self.load_data()
        self.templates = "a photo of a {}, a type of aircraft"

    def _read_split_file(self, split_file: str):
        """通用 split 文件读取逻辑"""
        filepath = os.path.join(self.dataset_dir, split_file)
        items = []

        if not os.path.exists(filepath):
            raise FileNotFoundError(f"❌ Split file not found: {filepath}")

        with open(filepath, "r") as f:
            for line in f:
                parts = line.strip().split(" ")
                if len(parts) < 2:
                    continue
                imname = parts[0] + ".jpg"
                classname = " ".join(parts[1:])
                impath = os.path.join(self.image_dir, imname)
                label = self.cname2lab.get(classname)
                items.append((impath, label, classname))
        return items

    def load_data(self):
        """加载类名、类别映射、训练/验证/测试划分"""
        variants_path = os.path.join(self.dataset_dir, "variants.txt")

        with open(variants_path, "r") as f:
            self.class_names = [line.strip() for line in f if line.strip()]

        self.cname2lab = {c: i for i, c in enumerate(self.class_names)}

        # 读取不同 split 文件
        train_items = self._read_split_file("images_variant_train.txt")
        val_items = self._read_split_file("images_variant_val.txt")
        test_items = self._read_split_file("images_variant_test.txt")

        # train = train + val
        all_train = train_items + val_items
        self.img_list_train = [x[0] for x in all_train]
        self.label_list_train = [x[1] for x in all_train]
        self.img_list_test = [x[0] for x in test_items]
        self.label_list_test = [x[1] for x in test_items]






