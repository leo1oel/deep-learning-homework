from PIL import Image
import os
import numpy as np
import pickle
from typing import Any, Callable, Optional, Tuple
from torchvision.datasets.vision import VisionDataset

class CIFAR10_4x(VisionDataset):
    """
    Args:
        root (string): Root directory of dataset where directory
            ``cifar-10-batches-py`` exists or will be saved to if download is set to True.
        split : train, valid or test
        transform (callable, optional): A function/transform that takes in an PIL image
            and returns a transformed version. E.g, ``transforms.RandomCrop``
        target_transform (callable, optional): A function/transform that takes in the
            target and transforms it.
    """
    base_folder = 'cifar_10_4x'
    file_dic = {"train": "train", "valid": "valid", "test": "test"}
    meta = {
        'filename': 'batches.meta',
        'key': 'label_names',
    }

    def __init__(
        self,
        root: str,
        split: str = 'train',
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ) -> None:
        super(CIFAR10_4x, self).__init__(root, transform=transform, target_transform=target_transform)
        self.split = split  # training set or test set
        file_name = self.file_dic[split]
        self.data: Any = []
        self.targets = []
        
        # now load the picked numpy arrays
        file_path = os.path.join(self.root, self.base_folder, file_name)
        with open(file_path, 'rb') as f:
            entry = pickle.load(f, encoding='latin1')
            
            # 处理数据, 注意不同的数据格式
            if 'data' in entry:
                data = entry['data']
                
                # 检查数据形状以确定是哪种格式
                if len(data.shape) == 2 and data.shape[1] == 3072:  # 扁平化的标准CIFAR-10
                    # 重塑为(N, 32, 32, 3)
                    self.data = data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
                    print(f"加载了标准CIFAR-10格式的{split}数据: {self.data.shape}")
                else:  # 假设是高分辨率版本(N, 128, 128, 3)或其他格式
                    self.data = data
                    print(f"加载了{split}数据: {self.data.shape}")
            else:
                raise ValueError(f"在{file_name}中未找到'data'键")
            
            # 处理标签
            if 'labels' in entry:
                self.targets.extend(entry['labels'])
            elif 'fine_labels' in entry:
                self.targets.extend(entry['fine_labels'])
            else:
                raise ValueError(f"在{file_name}中未找到标签")
        
        self._load_meta()

    def _load_meta(self) -> None:
        path = os.path.join(self.root, self.base_folder, self.meta['filename'])
        with open(path, 'rb') as infile:
            data = pickle.load(infile, encoding='latin1')
            if self.meta['key'] in data:
                self.classes = data[self.meta['key']]
            else:
                print(f"警告: 元数据文件中未找到{self.meta['key']}键")
                self.classes = [f'class_{i}' for i in range(10)]  # 假设有10个类
        self.class_to_idx = {_class: i for i, _class in enumerate(self.classes)}

    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        """
        Args:
            index (int): Index
        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        img, target = self.data[index], self.targets[index]
        
        # 确保img是numpy数组并且是(H, W, C)格式
        if not isinstance(img, np.ndarray):
            img = np.array(img)
        
        # 转换为PIL Image
        img = Image.fromarray(img)
        
        if self.transform is not None:
            img = self.transform(img)
        
        if self.target_transform is not None:
            target = self.target_transform(target)
            
        return img, target

    def __len__(self) -> int:
        return len(self.data)

    def extra_repr(self) -> str:
        return "Split: {}".format(self.split)