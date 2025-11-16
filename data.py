import numpy as np
import torchvision.transforms as T
import torch
import torchvision
from torch.utils.data import DataLoader
import sklearn.datasets
from ucimlrepo import fetch_ucirepo
import medmnist
# torch.multiprocessing.set_sharing_strategy('file_system')

MNIST_SIZE = 28
SVHN_SIZE = 32
CIFAR_SIZE = 32
CIFAR_ANIMALS = [2,3,4,5,6,7]
CIFAR_OBJECTS = [0,1,8,9]
IMAGENET_SIZE = 224
PATH = "./data"
NUM_WORKERS = 4
PIN_MEMORY = True



def get_data_ood(data_id, data_ood, batch_size=1024):
    num = 10000
    if data_id == "mnist":
        transforms = T.Compose([T.Resize(MNIST_SIZE),
                                T.ToTensor(), T.Lambda(lambda x: torch.flatten(x))])
        id = torchvision.datasets.MNIST(root=PATH, train=False, download=True, transform=transforms)
    elif data_id == "cifar10":
        transforms = T.Compose([T.Resize((CIFAR_SIZE, CIFAR_SIZE)),
                                T.ToTensor(),
                                T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
        id = torchvision.datasets.CIFAR10(root=PATH, train=False, download=True, transform=transforms)
    elif data_id == "cifar100":
        transforms = T.Compose([T.Resize((CIFAR_SIZE, CIFAR_SIZE)),
                                T.ToTensor(),
                                T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
        id = torchvision.datasets.CIFAR100(root=PATH, train=False, download=True, transform=transforms)
    elif data_id == "cifar64":
        transforms = T.Compose([T.Resize(CIFAR_SIZE),
                                T.ToTensor(),
                                T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
        data = torchvision.datasets.CIFAR10(root=PATH, train=False, download=True, transform=transforms)
        idxs = torch.tensor([i for i in range(len(data)) if data.targets[i] in CIFAR_ANIMALS])
        id = torch.utils.data.Subset(data, idxs)
    elif data_id == "imagenet":
        transforms = T.Compose([T.Resize((IMAGENET_SIZE, IMAGENET_SIZE)),
                                T.ToTensor(),
                                T.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])])
        id = torchvision.datasets.ImageNet(root=PATH + "/imagenet/", split="val", transform=transforms)
    elif data_id == "food101":
        transforms = T.Compose([T.Resize((IMAGENET_SIZE, IMAGENET_SIZE)), T.ToTensor()])
        id = torchvision.datasets.Food101(root="./data", split="test", download=True,
                                            transform=transforms)
    else:
        raise ValueError("Invalid id dataset name")

    if data_ood == "mnist":
        transforms.transforms.insert(0, T.Grayscale(3))
        ood = torchvision.datasets.MNIST(root=PATH, train=False, download=True, transform=transforms)
    elif data_ood == "fmnist":
        ood = torchvision.datasets.FashionMNIST(root=PATH, train=False, download=True, transform=transforms)
    elif data_ood == "cifar10":
        ood = torchvision.datasets.CIFAR10(root=PATH, train=False, download=True, transform=transforms)
    elif data_ood == "cifar100":
        ood = torchvision.datasets.CIFAR100(root=PATH, train=False, download=True, transform=transforms)
    elif data_ood == "cifar64":
        data = torchvision.datasets.CIFAR10(root=PATH, train=False, download=True, transform=transforms)
        idxs = torch.tensor([i for i in range(len(data)) if data.targets[i] in CIFAR_OBJECTS])
        ood = torch.utils.data.Subset(data, idxs)
    elif data_ood == 'svhn':
        ood = torchvision.datasets.SVHN(root=PATH, split="test", download=True, transform=transforms)
    elif data_ood == 'places365':
        ood = torchvision.datasets.Places365(root=PATH, split="val", download=False, small=True, transform=transforms)
    elif data_ood == "imagenet":
        ood = torchvision.datasets.ImageNet(root=PATH + "/imagenet/", split="val", transform=transforms)
    elif data_ood == "imageneta":
        num = 7500
        ood = torchvision.datasets.ImageFolder(root=PATH + "/imageneta/val/", transform=transforms)
    elif data_ood == "imageneto":
        num = 2000
        ood = torchvision.datasets.ImageFolder(root=PATH + "/imageneto/val/", transform=transforms)
    else:
        raise ValueError("Invalid ood dataset name")
    # balance the datasets
    random_id = torch.utils.data.RandomSampler(id, num_samples=num)
    random_ood = torch.utils.data.RandomSampler(ood, num_samples=num)
    id_loader = torch.utils.data.DataLoader(id, batch_size=batch_size, shuffle=False, num_workers=4, sampler=random_id)
    ood_loader = torch.utils.data.DataLoader(ood, batch_size=batch_size, shuffle=False, num_workers=4, sampler=random_ood)
    return id_loader, ood_loader


def get_data(dataset, batch_size=64, validate=False, portion=1.0, mode="train"):
    num = 10000
    if dataset == "mnist":
        train = torchvision.datasets.MNIST(root=PATH, train=True, download=True,
                                           transform=T.Compose([T.ToTensor(), torch.flatten]))
        test = torchvision.datasets.MNIST(root=PATH, train=False, download=True,
                                            transform=T.Compose([T.ToTensor(), torch.flatten]))
    elif dataset == "fmnist":
        tfs = T.Compose([T.ToTensor(), torch.flatten])
        train = torchvision.datasets.FashionMNIST(root="./data", train=True, download=True,
                                           transform=tfs)
        test = torchvision.datasets.FashionMNIST(root="./data", train=False, download=True,
                                          transform=tfs)
    elif dataset == "kmnist":
        train = torchvision.datasets.KMNIST(root="./data", train=True, download=True,
                                                  transform=T.ToTensor())
        test = torchvision.datasets.KMNIST(root="./data", train=False, download=True,
                                                 transform=T.ToTensor())
    elif dataset == "bloodmnist":
        train = medmnist.BloodMNIST(root="./data", split="train", download=True, transform=T.ToTensor())
        train.labels = np.squeeze(train.labels)
        test = medmnist.BloodMNIST(root="./data", split="test", download=True, transform=T.ToTensor())
        test.labels = np.squeeze(test.labels)
    elif dataset == "dermamnist":
        train = medmnist.DermaMNIST(root="./data", split="train", download=True, transform=T.ToTensor())
        train.labels = np.squeeze(train.labels)
        test = medmnist.DermaMNIST(root="./data", split="test", download=True, transform=T.ToTensor())
        test.labels = np.squeeze(test.labels)
    elif dataset == "pathmnist":
        train = medmnist.PathMNIST(root="./data", split="train", download=True, transform=T.ToTensor())
        train.labels = np.squeeze(train.labels)
        test = medmnist.PathMNIST(root="./data", split="test", download=True, transform=T.ToTensor())
        test.labels = np.squeeze(test.labels)
    elif dataset == "retinamnist":
        train = medmnist.RetinaMNIST(root="./data", split="train", download=True, transform=T.ToTensor())
        train.labels = np.squeeze(train.labels)
        test = medmnist.RetinaMNIST(root="./data", split="test", download=True, transform=T.ToTensor())
        test.labels = np.squeeze(test.labels)
    elif dataset == "octmnist":
        train = medmnist.OCTMNIST(root="./data", split="train", download=True,
                                  transform=T.Compose([T.ToTensor(), torch.flatten]))
        train.labels = np.squeeze(train.labels)
        test = medmnist.OCTMNIST(root="./data", split="test", download=True,
                                 transform=T.Compose([T.ToTensor(), torch.flatten]))
        test.labels = np.squeeze(test.labels)
    elif dataset == "organcmnist":
        train = medmnist.OrganCMNIST(root="./data", split="train", download=True,
                                  transform=T.Compose([T.ToTensor(), torch.flatten]))
        train.labels = np.squeeze(train.labels)
        test = medmnist.OrganCMNIST(root="./data", split="test", download=True,
                                 transform=T.Compose([T.ToTensor(), torch.flatten]))
        test.labels = np.squeeze(test.labels)
    elif dataset == "pneumoniamnist":
        train = medmnist.PneumoniaMNIST(root="./data", split="train", download=True,
                                  transform=T.Compose([T.ToTensor(), torch.flatten]))
        train.labels = np.squeeze(train.labels)
        test = medmnist.PneumoniaMNIST(root="./data", split="test", download=True,
                                 transform=T.Compose([T.ToTensor(), torch.flatten]))
        test.labels = np.squeeze(test.labels)
    elif dataset == "tissuemnist":
        train = medmnist.TissueMNIST(root="./data", split="train", download=True,
                                  transform=T.Compose([T.ToTensor(), torch.flatten]))
        train.labels = np.squeeze(train.labels)
        test = medmnist.TissueMNIST(root="./data", split="test", download=True,
                                 transform=T.Compose([T.ToTensor(), torch.flatten]))
        test.labels = np.squeeze(test.labels)
    elif dataset == "cifar10":
        train = torchvision.datasets.CIFAR10(root=PATH, train=True, download=True,
                                                  transform=T.Compose([T.RandomCrop(32, padding=4),
                                                                       T.RandomHorizontalFlip(),
                                                                       T.ToTensor(),
                                                                       T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))]))
        test = torchvision.datasets.CIFAR10(root=PATH, train=False, download=True,
                                                 transform=T.Compose([T.ToTensor(),
                                                                      T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))]))
    elif dataset == "svhn":
        train = torchvision.datasets.SVHN(root="./data", split="train", download=True,
                                                  transform=T.ToTensor())
        test = torchvision.datasets.SVHN(root="./data", split="test", download=True,
                                                 transform=T.ToTensor())
    elif dataset == "cifar100":
        train = torchvision.datasets.CIFAR100(root="./data", train=True, download=True,
                                            transform=T.Compose([T.Resize(CIFAR_SIZE),
                                                                 T.RandomCrop(32, padding=4),
                                                                 T.RandomHorizontalFlip(),
                                                                 T.RandomRotation(15),
                                                                 T.ToTensor(),
                                                                 T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))]))
        test = torchvision.datasets.CIFAR100(root="./data", train=False, download=True,
                                            transform=T.Compose([T.Resize(CIFAR_SIZE),
                                                                 T.ToTensor(),
                                                                 T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))]))
    elif dataset == "places":
        test = torchvision.datasets.Places365(root="./data",
                                              split="val",
                                              download=False,
                                              small=True,
                                              transform=T.Compose([T.ToTensor(), T.Resize((64, 64))]))
        test_loader = torch.utils.data.DataLoader(test, batch_size=64, shuffle=False)
        return None, test_loader
    elif dataset == "imagenet":
        transforms = T.Compose([T.Resize((IMAGENET_SIZE, IMAGENET_SIZE)),
                                T.ToTensor(),
                                T.Normalize(mean=[0.485, 0.456, 0.406],
                                            std=[0.229, 0.224, 0.225])])
        train = torchvision.datasets.ImageNet(root=PATH + "/imagenet/", split="train", transform=transforms)
        test = torchvision.datasets.ImageNet(root=PATH + "/imagenet/", split="val", transform=transforms)
    elif dataset == "food101":
        transforms = T.Compose([T.Resize((IMAGENET_SIZE, IMAGENET_SIZE)), T.ToTensor()])
        train = torchvision.datasets.Food101(root="./data", split="train", download=True,
                                            transform=transforms)
        test = torchvision.datasets.Food101(root="./data", split="test", download=True,
                                            transform=transforms)
    elif dataset == "poker":
        data = sklearn.datasets.fetch_openml(data_id=43955, as_frame=False, parser="auto")
        x = data.data
        y = data.target
        x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(x, y, test_size=0.3)
        return (x_train, y_train), (x_test, y_test)
    elif dataset == "covertype":
        data = fetch_ucirepo(id=31)
        x = data.data.features.to_numpy()
        y = data.data.targets.to_numpy()
        y = y.squeeze() - 1
        x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(x, y, test_size=0.3)
        return (x_train, y_train), (x_test, y_test)
    else:
        raise ValueError("Invalid dataset name")
    if validate:
        train, val = torch.utils.data.random_split(train, [0.9, 0.1])
        train, _ = torch.utils.data.random_split(train, [portion, 1-portion])
        train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
        val_loader = DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
        test_loader = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
        return train_loader, val_loader, test_loader
    else:
        if mode == "experiment":
            # use num instances
            random = torch.utils.data.RandomSampler(test, num_samples=num)
            test_loader = torch.utils.data.DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS,
                                                     sampler=random)
            return None, None, test_loader
        else:
            train, _ = torch.utils.data.random_split(train, [portion, 1 - portion])
            train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS)
            test_loader = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)
            return train_loader, None, test_loader

def loader_to_tensor(loader):
    x = []
    y = []
    for data in loader:
        x.append(data[0])
        y.append(data[1])
    x = torch.cat(x)
    y = torch.cat(y)
    return x, y
