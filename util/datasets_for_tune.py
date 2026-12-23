import os
import pickle
import random
import re
from collections import defaultdict

import PIL
import cv2
from PIL import Image
from torch.utils.data import Dataset
from strategies.components import (
    AugmentationStrategy,
    get_augmentation_strategy,
    register_augmentation,
)

from torchvision import transforms


# Single source of truth for the research validation source. Per CLAUDE.md,
# evaluation, admission, promotion, and final reporting read the dataset TEST
# folder. Flip this one constant to "train_holdout" to switch every entrypoint
# to the deterministic TRAIN-only 20% holdout instead.
DEFAULT_RESEARCH_VALIDATION_SOURCE = "test"


def get_research_validation_source(args):
    """Return the active validation source for evaluation/admission/promotion.

    A profile-pinned ``research.validation_source`` (mapped to
    ``args.research_validation_source``) wins; otherwise the built-in default
    constant applies, so CLI-only runs and tests stay consistent with
    configured runs without editing them.
    """
    return str(getattr(
        args, "research_validation_source", DEFAULT_RESEARCH_VALIDATION_SOURCE))


def _build_standard_transform(is_train, args):
    """Deterministic standard preprocessing shared by train and evaluation."""
    del is_train
    return transforms.Compose([
        transforms.Resize(256, interpolation=PIL.Image.BICUBIC),
        transforms.CenterCrop(args.input_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


class RepeatChannels:
    """Repeat a single SAR amplitude channel for a three-channel backbone."""

    def __call__(self, tensor):
        if tensor.shape[0] == 1:
            return tensor.repeat(3, 1, 1)
        return tensor


def _build_sar_rsi_mstar_transform(is_train, args):
    """SAR-RSI/Dassl-compatible MSTAR preprocessing.

    The paper checkpoint expects raw ToTensor intensities.  Normalization is
    retained only as an explicit research option; it must never silently alter
    the reference baseline.
    """
    del is_train
    crop_size = int(getattr(args, "mstar_center_crop", 128))
    mean = float(getattr(args, "sar_mean", 0.2109))
    std = float(getattr(args, "sar_std", 0.2178))
    transform_steps = [
        transforms.Grayscale(num_output_channels=1),
        transforms.CenterCrop((crop_size, crop_size)),
        transforms.Resize(
            (args.input_size, args.input_size),
            interpolation=PIL.Image.BICUBIC),
        transforms.ToTensor(),
    ]
    if bool(getattr(args, "sar_normalize", False)):
        transform_steps.append(transforms.Normalize(mean=[mean], std=[std]))
    transform_steps.append(RepeatChannels())
    return transforms.Compose(transform_steps)


label_int_dict = {
    'SOC': {'BMP2': 0, 'BTR70': 1, 'T72': 2, 'BTR_60': 3, '2S1': 4, 'BRDM_2': 5, 'D7': 6, 'T62': 7, 'ZIL131': 8,
            'ZSU_23_4': 9},
    'New_FUSAR': {'Bridges': 0, 'Cargo': 1, 'CoastalLands_island': 2, 'Fishing': 3, 'LandPatches': 4, 'OtherShip': 5,
                  'SeaClutterWaves': 6, 'SeaPatches': 7, 'StrongFalseAlarms': 8, 'Tanker': 9},
    'SAR-ACD': {'A220': 0, 'A330': 1, 'A320321': 2, 'ARJ21': 3, 'Boeing737': 4, 'Boeing787': 5},
    'fusar-ship': {'Cargo': 0, 'DiveVessel': 1, 'Dredger': 2, 'Fishing': 3, 'HighSpeedCraft': 4,
                   'LawEnforce': 5, 'Other': 6, 'Passenger': 7, 'PortTender': 8, 'Reserved': 9,
                   'SAR': 10, 'Tanker': 11, 'Tug': 12, 'Unspecified': 13, 'WingInGrnd': 14}
}

label_name_dict = {
    'SOC': {'BMP2': 'BMP2, a type of Infantry Fighting Vehicle',
            'BTR70': 'BTR70, a type of Armored Personnel Carrier',
            'T72': 'T72, a type of Tank',
            'BTR_60': 'BTR60, a type of Armored Personnel Carrier',
            '2S1': '2S1, a type of Self-propelled Artillery',
            'BRDM_2': 'BRDM2, a type of Amphibious Armored Scout Car',
            'D7': 'D7, a type of Bulldozer',
            'T62': 'T62, a type of Tank',
            'ZIL131': 'ZIL131, a type of Truck',
            'ZSU_23_4': 'ZSU234, a type of Self-propelled Anti-aircraft Gun'},
    'New_FUSAR': {'Bridges': 0, 'Cargo': 1, 'CoastalLands_island': 2, 'Fishing': 3, 'LandPatches': 4, 'OtherShip': 5,
                  'SeaClutterWaves': 6, 'SeaPatches': 7, 'StrongFalseAlarms': 8, 'Tanker': 9},
    'SAR-ACD': {'A220': 0, 'A330': 1, 'A320321': 2, 'ARJ21': 3, 'Boeing737': 4, 'Boeing787': 5},
    'fusar-ship': {'Cargo': 0, 'DiveVessel': 1, 'Dredger': 2, 'Fishing': 3, 'HighSpeedCraft': 4,
                   'LawEnforce': 5, 'Other': 6, 'Passenger': 7, 'PortTender': 8, 'Reserved': 9,
                   'SAR': 10, 'Tanker': 11, 'Tug': 12, 'Unspecified': 13, 'WingInGrnd': 14}
}



@register_augmentation("standard_sar")
class StandardSARAugmentation(AugmentationStrategy):
    """Fixed baseline preprocessing; stochastic variants use another component."""

    @classmethod
    def get_search_space(cls):
        return {}

    @classmethod
    def build_train_transform(cls, args, mean, std):
        # mean/std are part of the common interface for future components.
        del mean, std
        return _build_standard_transform(True, args)


@register_augmentation("sar_rsi_mstar")
class SARRSIMSTARAugmentation(AugmentationStrategy):
    """Deterministic paper-style preprocessing for MSTAR SOC/EOC."""

    @classmethod
    def get_search_space(cls):
        return {}

    @classmethod
    def validate_args(cls, args):
        if getattr(args, "sampling_protocol", "percent") != "fewshot":
            raise ValueError(
                "sar_rsi_mstar requires --sampling_protocol fewshot")

    @classmethod
    def build_train_transform(cls, args, mean, std):
        del mean, std
        return _build_sar_rsi_mstar_transform(True, args)


def build_transform(is_train, args):
    if is_train:
        component = get_augmentation_strategy(args)
        component.validate_args(args)
        return component.build_train_transform(
            args, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    if getattr(args, "sampling_protocol", "percent") == "fewshot":
        return _build_sar_rsi_mstar_transform(False, args)
    return _build_standard_transform(False, args)

class Datum:
    def __init__(self, impath="", label=0, domain=0, classname=""):
        assert isinstance(impath, str)
        assert os.path.isfile(impath)

        self._impath = impath
        self._label = label
        self._domain = domain
        self._classname = classname

    @property
    def impath(self):
        return self._impath

    @property
    def label(self):
        return self._label

    @property
    def domain(self):
        return self._domain

    @property
    def classname(self):
        return self._classname


_MSTAR_SOC_LABELS = {
    "BMP2": (0, "BMP2, a type of Infantry Fighting Vehicle"),
    "BTR70": (1, "BTR70, a type of Armored Personnel Carrier"),
    "T72": (2, "T72, a type of Tank"),
    "BTR60": (3, "BTR60, a type of Armored Personnel Carrier"),
    "BTR_60": (3, "BTR60, a type of Armored Personnel Carrier"),
    "2S1": (4, "2S1, a type of Self-propelled Artillery"),
    "BRDM2": (5, "BRDM2, a type of Amphibious Armored Scout Car"),
    "BRDM_2": (5, "BRDM2, a type of Amphibious Armored Scout Car"),
    "D7": (6, "D7, a type of Bulldozer"),
    "T62": (7, "T62, a type of Tank"),
    "ZIL131": (8, "ZIL131, a type of Truck"),
    "ZSU234": (9, "ZSU234, a type of Self-propelled Anti-aircraft Gun"),
    "ZSU_23_4": (9, "ZSU234, a type of Self-propelled Anti-aircraft Gun"),
}

_MSTAR_EOC1_LABELS = {
    "2S1": (0, "2S1, a type of Self-propelled Artillery"),
    "BRDM2": (1, "BRDM2, a type of Amphibious Armored Scout Car"),
    "BRDM_2": (1, "BRDM2, a type of Amphibious Armored Scout Car"),
    "T72": (2, "T72, a type of Tank"),
    "ZSU234": (3, "ZSU234, a type of Self-propelled Anti-aircraft Gun"),
    "ZSU_23_4": (3, "ZSU234, a type of Self-propelled Anti-aircraft Gun"),
}

_MSTAR_EOC2_LABELS = {
    "BMP2": (0, "BMP2, a type of Infantry Fighting Vehicle"),
    "BRDM2": (1, "BRDM2, a type of Amphibious Armored Scout Car"),
    "BRDM_2": (1, "BRDM2, a type of Amphibious Armored Scout Car"),
    "BTR70": (2, "BTR70, a type of Armored Personnel Carrier"),
    "T72": (3, "T72, a type of Tank"),
}

SARRSI_DATASET_SPECS = {
    "SOC": {
        "directories": ("SOC", "MSTAR_SOC"),
        "labels": _MSTAR_SOC_LABELS,
        "num_classes": 10,
        "scenario": "soc",
    },
    "MSTAR_SOC": {
        "directories": ("MSTAR_SOC", "SOC"),
        "labels": _MSTAR_SOC_LABELS,
        "num_classes": 10,
        "scenario": "soc",
    },
    "MSTAR_EOC1": {
        "directories": ("MSTAR_EOC1",),
        "labels": _MSTAR_EOC1_LABELS,
        "num_classes": 4,
        "scenario": "eoc_depression",
    },
    "MSTAR_EOC1_45": {
        "directories": ("MSTAR_EOC1_45",),
        "labels": _MSTAR_EOC1_LABELS,
        "num_classes": 4,
        "scenario": "eoc_depression_45",
    },
    "MSTAR_EOC2C": {
        "directories": ("MSTAR_EOC2C",),
        "labels": _MSTAR_EOC2_LABELS,
        "num_classes": 4,
        "scenario": "eoc_configuration",
    },
    "MSTAR_EOC2V": {
        "directories": ("MSTAR_EOC2V",),
        "labels": _MSTAR_EOC2_LABELS,
        "num_classes": 4,
        "scenario": "eoc_version",
    },
}


def sampling_seed(args):
    """Keep a frozen data split while varying training randomness."""
    value = getattr(args, "sampling_seed", None)
    return int(args.seed if value is None else value)


def dataset_protocol_identity(args):
    """Canonical data protocol fields used by study/run isolation."""
    name = args.dataset_name
    if getattr(args, "sampling_protocol", "percent") == "fewshot":
        spec = SARRSI_DATASET_SPECS[name]
        normalized = bool(getattr(args, "sar_normalize", False))
        return {
            "sampling_protocol": "fewshot",
            "dataset_name": name,
            "scenario": spec["scenario"],
            "num_shots": int(args.num_shots),
            "seed": sampling_seed(args),
            "train_val_split": float(getattr(args, "train_val_split", 0.2)),
            "validation_source": get_research_validation_source(args),
            "preprocessing": (
                f"sar_rsi_mstar_crop{int(getattr(args, 'mstar_center_crop', 128))}"
                f"_resize{int(args.input_size)}_gray3_"
                f"{'normalize' if normalized else 'raw01'}"),
            "mstar_center_crop": int(getattr(args, "mstar_center_crop", 128)),
            "sar_normalize": normalized,
            "sar_mean": float(getattr(args, "sar_mean", 0.2109)),
            "sar_std": float(getattr(args, "sar_std", 0.2178)),
        }
    return {
        "sampling_protocol": "percent",
        "dataset_name": name,
        "percent": float(args.percent),
        "seed": sampling_seed(args),
        "validation_source": get_research_validation_source(args),
        "preprocessing": "resize256_crop_input_normalize05",
    }


def get_num_classes(dataset_name, sampling_protocol="percent"):
    if sampling_protocol == "fewshot":
        if dataset_name not in SARRSI_DATASET_SPECS:
            raise KeyError(
                f"No SAR-RSI dataset specification for {dataset_name!r}")
        return int(SARRSI_DATASET_SPECS[dataset_name]["num_classes"])
    return len(label_int_dict[dataset_name])


class SARRSIFewShotDataset(Dataset):
    """Deterministic SOC/EOC K-shot dataset.

    Training samples come from TRAIN. Evaluation reads the TEST directory by
    default; ``validation_source="train_holdout"`` opts into a deterministic
    stratified holdout from TRAIN instead.
    """

    extensions = {".jpeg", ".jpg", ".png", ".tif", ".tiff"}

    def __init__(self, root, dataset_name, num_shots, seed, split,
                 transform, validation_source=DEFAULT_RESEARCH_VALIDATION_SOURCE,
                 val_fraction=0.2):
        if dataset_name not in SARRSI_DATASET_SPECS:
            raise KeyError(f"Unknown SAR-RSI dataset: {dataset_name!r}")
        self.root = os.path.abspath(os.path.expanduser(root))
        self.dataset_name = dataset_name
        self.transform = transform
        self.spec = SARRSI_DATASET_SPECS[dataset_name]
        self.dataset_dir = self._resolve_dataset_dir()
        all_train = self._read_data(os.path.join(self.dataset_dir, "TRAIN"))
        if not all_train:
            raise ValueError(f"No TRAIN images found in {self.dataset_dir}")
        expected_labels = set(range(int(self.spec["num_classes"])))
        observed_labels = {row.label for row in all_train}
        if observed_labels != expected_labels:
            raise ValueError(
                f"Dataset {dataset_name!r} TRAIN labels are "
                f"{sorted(observed_labels)}, expected {sorted(expected_labels)}")
        train_pool, validation_pool = self._split_trainval(
            all_train, seed, val_fraction)
        sampled_train = self._sample_per_class(
            train_pool, num_shots, seed)

        if split == "train":
            self.datas_list = sampled_train
        elif split == "validation":
            if validation_source != "train_holdout":
                raise ValueError(
                    "validation split requires validation_source=train_holdout")
            self.datas_list = validation_pool
        elif split == "test":
            self.datas_list = self._read_data(
                os.path.join(self.dataset_dir, "TEST"))
            if not self.datas_list:
                raise ValueError(f"No TEST images found in {self.dataset_dir}")
            test_labels = {row.label for row in self.datas_list}
            if test_labels != expected_labels:
                raise ValueError(
                    f"Dataset {dataset_name!r} TEST labels are "
                    f"{sorted(test_labels)}, expected {sorted(expected_labels)}")
        else:
            raise ValueError(f"Unknown split: {split!r}")

    def _resolve_dataset_dir(self):
        for directory in self.spec["directories"]:
            candidate = os.path.join(self.root, directory)
            if os.path.isdir(candidate):
                return candidate
        expected = ", ".join(self.spec["directories"])
        raise FileNotFoundError(
            f"Dataset {self.dataset_name!r} was not found under {self.root}; "
            f"expected one of: {expected}")

    def _read_data(self, image_dir):
        labels = self.spec["labels"]
        items = []
        if not os.path.isdir(image_dir):
            return items
        for current_root, _, files in os.walk(image_dir):
            for filename in sorted(files):
                if os.path.splitext(filename)[1].lower() not in self.extensions:
                    continue
                path = os.path.join(current_root, filename)
                relative = os.path.relpath(path, image_dir).split(os.sep)
                class_dir = relative[0]
                if class_dir not in labels:
                    raise KeyError(
                        f"Unknown class directory {class_dir!r} in {image_dir}")
                label, classname = labels[class_dir]
                items.append(Datum(path, label, classname=classname))
        return items

    @staticmethod
    def _group_by_label(items):
        grouped = defaultdict(list)
        for item in items:
            grouped[item.label].append(item)
        return grouped

    @classmethod
    def _split_trainval(cls, items, seed, val_fraction):
        if not 0.0 < val_fraction < 1.0:
            raise ValueError("train_val_split must be between 0 and 1")
        rng = random.Random(int(seed))
        train, validation = [], []
        grouped = cls._group_by_label(items)
        for label in sorted(grouped):
            rows = list(grouped[label])
            rng.shuffle(rows)
            count = max(1, round(len(rows) * val_fraction))
            validation.extend(rows[:count])
            train.extend(rows[count:])
        return train, validation

    @classmethod
    def _sample_per_class(cls, items, num_shots, seed):
        if num_shots < 1:
            return list(items)
        rng = random.Random(int(seed))
        output = []
        grouped = cls._group_by_label(items)
        for label in sorted(grouped):
            rows = list(grouped[label])
            if len(rows) < num_shots:
                raise ValueError(
                    f"Class {label} has {len(rows)} training samples, fewer "
                    f"than requested {num_shots}-shot")
            output.extend(rng.sample(rows, int(num_shots)))
        return output

    def __getitem__(self, index):
        row = self.datas_list[index]
        with Image.open(row.impath) as image:
            image = image.convert("L")
            if self.transform is not None:
                image = self.transform(image)
        return image, row.label

    def __len__(self):
        return len(self.datas_list)


class Few_shot_dataset_test(Dataset):
    def __init__(self, root, dataset_name, transform):
        super(Few_shot_dataset_test, self).__init__()
        self.transform = transform
        self.root = root
        self.dataset_name = dataset_name
        self.dataset_dir = os.path.join(self.root, self.dataset_name)
        self.label_int = label_int_dict[dataset_name]
        self.label_name = label_name_dict[dataset_name]

        test_dataset_dir = os.path.join(self.dataset_dir, 'TEST')
        test_dataset = self.read_data(self.label_int, self.label_name, test_dataset_dir)

        self.datas_list = test_dataset

    def read_data(self, label_int, label_name, image_dir):
        items = []

        for root, dirs, files in os.walk(image_dir):
            files = sorted(files)
            for file in files:
                if os.path.splitext(file)[1].lower() in {'.jpeg', '.jpg', '.png', '.tiff', '.tif'}:
                    impath = os.path.join(root, file)
                    path_parts = re.split(r'[/\\]+', impath)
                    idx = path_parts.index(self.dataset_name)
                    label = label_int[path_parts[idx + 2]]
                    classname = label_name[path_parts[idx + 2]]
                    item = Datum(impath=impath, label=label, classname=classname)
                    items.append(item)
        return items

    def __getitem__(self, idx):
        img_dir = self.datas_list[idx].impath
        img = cv2.imread(img_dir, cv2.IMREAD_COLOR)
        img = Image.fromarray(img)
        label = self.datas_list[idx].label
        if self.transform:
            img = self.transform(img)
        return img, label

    def __len__(self):
        return len(self.datas_list)


class Few_shot_dataset_train(Few_shot_dataset_test):
    def __init__(self, root, dataset_name, num_shots, seed, transform):
        Few_shot_dataset_test.__init__(self, root, dataset_name, transform)
        self.seed = seed
        self.root = root
        self.num_shots = num_shots
        self.dataset_name = dataset_name
        self.dataset_dir = os.path.join(self.root, self.dataset_name)
        self.spilt_few_shot_dir = os.path.join(self.dataset_dir, 'spilt_few_shot')
        os.makedirs(self.spilt_few_shot_dir, exist_ok=True)

        train_dataset_dir = os.path.join(self.dataset_dir, 'TRAIN')
        train_dataset = self.read_data(self.label_int, self.label_name, train_dataset_dir)

        self.split_few_shot_file = os.path.join(self.spilt_few_shot_dir, f'{self.num_shots}-shots-{self.seed}.pkl')
        if not os.path.exists(self.split_few_shot_file):
            few_shot_file = self.generate_few_shot_dataset(train_dataset)
            with open(self.split_few_shot_file, 'wb') as file:
                pickle.dump(few_shot_file, file, protocol=pickle.HIGHEST_PROTOCOL)
        with open(self.split_few_shot_file, 'rb') as file:
            self.datas_list = pickle.load(file)

        self.transform = transform

    def generate_few_shot_dataset(self, *datasources, repeat=False):
        if self.num_shots < 1:
            if len(datasources) == 1:
                return datasources[0]
            return datasources

        print(f"Creating a {self.num_shots}-shot dataset")

        output = []

        for data_source in datasources:
            tracker = self.split_dataset_by_label(data_source)
            dataset = []

            rng = random.Random(self.seed)
            for label, items in tracker.items():
                if len(items) >= self.num_shots:
                    sampled_items = rng.sample(items, self.num_shots)
                else:
                    if repeat:
                        sampled_items = rng.choices(items, k=self.num_shots)
                    else:
                        sampled_items = items
                dataset.extend(sampled_items)

            output.append(dataset)

        if len(output) == 1:
            return output[0]

        return output

    def split_dataset_by_label(self, items):
        output = defaultdict(list)

        for item in items:
            output[item.label].append(item)

        return output


class Percent_shot_dataset(Few_shot_dataset_test):
    def __init__(self, root, dataset_name, percent, seed, transform):
        super().__init__(root, dataset_name, transform)
        self.percent = percent
        self.seed = seed
        self.dataset_dir = os.path.join(self.root, self.dataset_name)
        self.spilt_few_shot_dir = os.path.join(self.dataset_dir, 'spilt_few_shot')
        os.makedirs(self.spilt_few_shot_dir, exist_ok=True)

        train_dataset_dir = os.path.join(self.dataset_dir, 'TRAIN')
        train_dataset = self.read_data(self.label_int, self.label_name, train_dataset_dir)

        self.split_percent_file = os.path.join(self.spilt_few_shot_dir, f'{self.percent}-nums-{self.seed}.pkl')
        if not os.path.exists(self.split_percent_file):
            few_shot_file = self.generate_percent_dataset(train_dataset)
            with open(self.split_percent_file, 'wb') as file:
                pickle.dump(few_shot_file, file, protocol=pickle.HIGHEST_PROTOCOL)
        with open(self.split_percent_file, 'rb') as file:
            self.datas_list = pickle.load(file)

        self.transform = transform

    def generate_percent_dataset(self, *datasources, repeat=False):
        if self.percent == 0.:
            if len(datasources) == 1:
                return datasources[0]
            return datasources

        print(f"Creating a {self.percent}-dataset")

        output = []

        for data_source in datasources:
            tracker = self.split_dataset_by_label(data_source)
            dataset = []

            rng = random.Random(self.seed)
            for label, items in tracker.items():
                sampled_items = rng.sample(items, int(self.percent * len(items)))
                # else:
                #     if repeat:
                #         sampled_items = random.choices(items, k=self.num_shots)
                #     else:
                #         sampled_items = items
                dataset.extend(sampled_items)

            output.append(dataset)

        if len(output) == 1:
            return output[0]

        return output

    def split_dataset_by_label(self, items):
        output = defaultdict(list)

        for item in items:
            output[item.label].append(item)

        return output


class Percent_holdout_dataset(Few_shot_dataset_test):
    """Validation complement of the deterministic percentage training subset.

    AutoResearch can use this split instead of TEST when a protocol opts into
    ``--research_validation_source train_holdout``.
    """

    def __init__(self, root, dataset_name, percent, seed, transform):
        Dataset.__init__(self)
        self.transform = transform
        self.root = root
        self.dataset_name = dataset_name
        self.dataset_dir = os.path.join(self.root, self.dataset_name)
        self.label_int = label_int_dict[dataset_name]
        self.label_name = label_name_dict[dataset_name]

        train_dataset_dir = os.path.join(self.dataset_dir, 'TRAIN')
        all_train = self.read_data(
            self.label_int, self.label_name, train_dataset_dir)
        selected = Percent_shot_dataset(
            root, dataset_name, percent, seed, transform=None)
        selected_paths = {item.impath for item in selected.datas_list}
        self.datas_list = [
            item for item in all_train if item.impath not in selected_paths]
        if not self.datas_list:
            raise ValueError(
                "The TRAIN holdout is empty; reduce --percent or use "
                "--research_validation_source test explicitly")


def build_dataset(is_train, args):
    transform = build_transform(is_train, args)
    if is_train:
        dataset = Few_shot_dataset_train(args.data_path, args.dataset_name, args.num_shots, sampling_seed(args), transform)

    else:
        dataset = Few_shot_dataset_test(args.data_path, args.dataset_name, transform)

    return dataset


def build_dataset_percent(is_train, args):
    transform = build_transform(is_train, args)
    if is_train:
        dataset = Percent_shot_dataset(args.data_path, args.dataset_name, args.percent, sampling_seed(args), transform)

    else:
        source = get_research_validation_source(args)
        if source == "train_holdout":
            dataset = Percent_holdout_dataset(
                args.data_path, args.dataset_name, args.percent, sampling_seed(args),
                transform)
        elif source == "test":
            dataset = Few_shot_dataset_test(
                args.data_path, args.dataset_name, transform)
        else:
            raise ValueError(
                f"Unknown research validation source: {source!r}")

    return dataset


def build_dataset_for_protocol(is_train, args):
    """Build the active percent or SAR-RSI K-shot protocol dataset."""
    protocol = getattr(args, "sampling_protocol", "percent")
    if protocol == "percent":
        return build_dataset_percent(is_train, args)
    if protocol != "fewshot":
        raise ValueError(f"Unknown sampling protocol: {protocol!r}")

    transform = build_transform(is_train, args)
    if is_train:
        split = "train"
        validation_source = "train_holdout"
    else:
        validation_source = get_research_validation_source(args)
        split = "validation" if validation_source == "train_holdout" else "test"
    return SARRSIFewShotDataset(
        args.data_path,
        args.dataset_name,
        args.num_shots,
        sampling_seed(args),
        split,
        transform,
        validation_source=validation_source,
        val_fraction=getattr(args, "train_val_split", 0.2),
    )


if __name__ == '__main__':
    path = r'D:\dateset\SAR\MSTAR_JPEG_E'
    dataset_soc_train = Few_shot_dataset_train(path, 'New_FUSAR', 5, 2, None)

    dataset_soc_test = Few_shot_dataset_test(path, 'New_FUSAR', None)
    print(len(dataset_soc_train))
    print(len(dataset_soc_test))
