import torch.nn as nn
import torchvision.models as tm
from transformers import AutoModelForImageClassification
from laplace import Laplace
from resnet import ResNet18


def get_model(unc_method, base_model, num_classes=10, features_in=784):
    if unc_method == "ensemble":
        return get_base_model(base_model, num_classes)
    elif unc_method == "dropout":
        return Bayes(get_base_model(base_model, num_classes, True, features_in), num_classes)
    elif unc_method == "laplace":
        return Laplacian(get_base_model(base_model, num_classes), num_classes)
    else:
        raise ValueError("Invalid uncertainty method")


def get_base_model(base_model, num_classes=10, use_dropout=False, features_in=784):
    if base_model == "cnn":
        return CNN(num_classes=num_classes, use_dropout=use_dropout)
    elif base_model == "lenet":
        return LeNet(use_dropout)
    elif base_model == "fcnet":
        return FCNet(use_dropout=use_dropout, features_in=features_in, num_classes=num_classes)
    elif base_model == "resnet":
        return ResNet(BasicBlock, [2, 2, 2, 2], use_dropout=use_dropout, num_classes=num_classes)
    elif base_model == "efficientnet":
        return EfficientNet(use_dropout=use_dropout, num_classes=num_classes)
    elif base_model == "vit":
        return ViT(num_classes=num_classes, use_dropout=use_dropout)
    else:
        raise ValueError("Invalid model name")


class ViT(nn.Module):
    def __init__(self, num_classes=101, use_dropout=False):
        super().__init__()
        self.use_dropout = use_dropout
        self.model = AutoModelForImageClassification.from_pretrained("nateraw/food")

    def forward(self, x):
        x = self.model.vit(x)
        x = x[0]
        if self.use_dropout and not self.training:
            x = F.dropout(x, training=True)
        x = self.model.classifier(x[:, 0, :])
        return x

    def predict(self, x):
        return self.forward(x)

'''ResNet in PyTorch.
Adapted from https://github.com/kuangliu/pytorch-cifar

For Pre-activation ResNet, see 'preact_resnet.py'.

Reference:
[1] Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
    Deep Residual Learning for Image Recognition. arXiv:1512.03385
'''
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion *
                               planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion*planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10, use_dropout=False):
        super(ResNet, self).__init__()
        self.in_planes = 64
        self.use_dropout = use_dropout
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.linear = nn.Linear(512*block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        if self.use_dropout and not self.training:
            out = F.dropout(out, training=True)
        out = self.linear(out)
        return out

    def predict(self, x):
        return self.forward(x)


def ResNet18():
    return ResNet(BasicBlock, [2, 2, 2, 2])


def ResNet34():
    return ResNet(BasicBlock, [3, 4, 6, 3])


def ResNet50():
    return ResNet(Bottleneck, [3, 4, 6, 3])


def ResNet101():
    return ResNet(Bottleneck, [3, 4, 23, 3])


def ResNet152():
    return ResNet(Bottleneck, [3, 8, 36, 3])


def test():
    net = ResNet18()
    y = net(torch.randn(1, 3, 32, 32))
    print(y.size())

# test()


class EfficientNet(nn.Module):
    def __init__(self, num_classes=10, use_dropout=False):
        super().__init__()
        self.use_dropout = use_dropout
        self.model = tm.efficientnet_v2_s(weights=tm.EfficientNet_V2_S_Weights.DEFAULT)

    def forward(self, x):
        x = self.model.features(x)
        x = self.model.avgpool(x)
        x = torch.flatten(x, 1)
        if self.use_dropout and not self.training:
            x = F.dropout(x, training=True)
        x = self.model.classifier(x)
        return x

    def predict(self, x):
        return self.forward(x)

class LeNet(nn.Module):
    def __init__(self, use_dropout=False):
        super().__init__()
        self.use_dropout = use_dropout
        self.conv1 = nn.Conv2d(1, 20, kernel_size=5)
        self.conv2 = nn.Conv2d(20, 50, kernel_size=5)
        self.fc1 = nn.Linear(800, 500)
        # self.fc1 = nn.Linear(1250, 500)
        self.fc2 = nn.Linear(500, 10)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2(x), 2))
        x = x.view(x.size()[0], -1)
        x = F.relu(self.fc1(x))
        if self.use_dropout and not self.training:
            x = F.dropout(x, training=True)
        x = self.fc2(x)
        return x


class CNN(nn.Module):

    def __init__(self, num_classes=10, use_dropout=False):
        super(CNN, self).__init__()
        # 1 input image channel, 6 output channels, 5x5 square convolution
        # kernel
        self.conv1 = nn.Conv2d(3, 32, 5)
        self.conv2 = nn.Conv2d(32, 64, 5)
        # self.conv3 = nn.Conv2d(64, 128, 3)
        self.fc1 = nn.Linear(1024, 800)
        self.fc2 = nn.Linear(800, num_classes)
        self.use_dropout = use_dropout

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), (2, 2))
        x = F.max_pool2d(F.relu(self.conv2(x)), (2, 2))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        if self.use_dropout:
            x = F.dropout(x, training=True)
        x = self.fc2(x)
        return x


class FCNet(nn.Module):
    def __init__(self, features_in=784, use_dropout=False, num_classes=10):
        super().__init__()
        features = 100
        self.fc1 = nn.Linear(features_in, features)
        self.fc2 = nn.Linear(features, features)
        self.fc3 = nn.Linear(features, num_classes)
        self.use_dropout = use_dropout

    def forward(self, x):
        x = F.relu(self.fc1(x))
        if self.use_dropout:
            x = F.dropout(x, training=True)
        x = F.relu(self.fc2(x))
        if self.use_dropout:
            x = F.dropout(x, training=True)
        x = self.fc3(x)
        return x

    def predict(self, x):
        return self.forward(x)


class Bayes(nn.Module):
    def __init__(self, base_model, num_classes=10):
        super().__init__()
        self.model = base_model
        self.num_classes = num_classes

    def forward(self, x):
        return self.model(x)

    def predict(self, x, samples=5):
        with torch.no_grad():
            preds = torch.empty((x.shape[0], self.num_classes, samples), device=x.device, dtype=x.dtype)
            for i in range(samples):
                preds[:, :, i] = F.softmax(self.model(x), dim=1)
        return preds

class Laplacian(nn.Module):
    def __init__(self, base_model, num_classes=10):
        super().__init__()
        self.model = base_model
        self.la = None
        self.num_classes = num_classes

    def fit(self, loader):
        self.la = Laplace(self.model,
                          'classification',
                          subset_of_weights='last_layer',
                          hessian_structure='kron') # last_layer and kron are defaults
        self.la.fit(loader)

    def forward(self, x):
        return self.model(x)

    def predict(self, x, samples=5):
        with torch.no_grad():
            preds = self.la.predictive_samples(x, pred_type='nn', n_samples=samples)
            preds = preds.swapdims(0, 1).swapdims(1, 2)
        return preds



class Ensemble(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.members = []
        self.num_classes = num_classes

    def predict(self, x, samples=5):
        if samples > len(self.members):
            raise ValueError("Not enough members in ensemble")
        preds = torch.empty((x.shape[0], self.num_classes, samples), device=x.device)
        with torch.no_grad():
            for i in range(samples):
                preds[:, :, i] = F.softmax(self.members[i](x), dim=1)
        return preds