import random
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

def load_mnist_plain(data_root, download=True):
    t = transforms.ToTensor()

    train_set = datasets.MNIST(
        root=str(data_root),
        train=True,
        download=download,
        transform=t,
    )

    test_set = datasets.MNIST(
        root=str(data_root),
        train=True,
        download=download,
        transform=t,
    )

    return train_set, test_set

def get_split_indices(
    train_set,
    test_set,
    initial_train_set_size=20,
    validation_set_size=100,
    test_set_size=2048,
    pool_set_size=2048,
):
    by_class = [[] for _ in range(10)]

    for i in range(len(train_set)):
      by_class[train_set[i][1]].append(i)

    initial_train_indices = []

    for c in range(10):
        initial_train_indices.extend(by_class[c][:initial_train_set_size//10])

    remaining = [i for i in range(len(train_set)) if i not in initial_train_indices]
    random.shuffle(remaining)
    
    pool_indices = remaining[validation_set_size:validation_set_size+pool_set_size]
    validation_indices = remaining[:validation_set_size]
    test_indices = list(range(test_set_size))


    return {
        "initial_train_indices": initial_train_indices,
        "pool_indices": pool_indices,
        "validation_indices": validation_indices,
        "test_indices": test_indices,
    }

def splits_from_indices(
        train_set,
        test_set,
        initial_train_indices,
        pool_indices,
        validation_indices,
        test_indices,
    ):

    initial_train_set = Subset(train_set, initial_train_indices)
    pool_set = Subset(train_set, pool_indices)
    validation_set = Subset(train_set, validation_indices)
    test_set = Subset(test_set, test_indices)

    return {
        "initial_train_set": initial_train_set,
        "pool_set": pool_set,
        "validation_set": validation_set,
        "test_set": test_set,
    }