import numpy as np
import scipy
import torch
from tqdm import tqdm

EPS = 1e-25


def get_best_gpu():
    u = [torch.cuda.utilization(i) for i in range(torch.cuda.device_count())]
    return f"cuda:{u.index(min(u))}"

@torch.no_grad()
def accuracy(model, loader, device='cpu'):
    model.eval().to(device)
    if hasattr(model, 'members'):
        for m in model.members:
            m.eval().to(device)
    correct = 0
    total = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model.predict(inputs)
        # if 3 dimensional output, average over samples
        if outputs.dim() == 3:
            outputs = outputs.mean(axis=2)
        correct += torch.sum(torch.argmax(outputs, dim=1) == targets)
        total += targets.shape[0]
    return correct/total


def total_variation_distance(p: np.array, q: np.array):
    """Compute the normalised total variation distance between two distributions."""
    tvd = 1/2 * np.sum(np.abs(p - q), axis=1)
    tvd /= (p.shape[1] / 2) # normalise by half the number of classes
    return tvd


def max_difference(p: np.array, q: np.array):
    """Compute the maximum difference between two distributions."""
    diff = np.max(np.abs(p - q), axis=1)
    return diff


def wasserstein_distance(p: np.array, q: np.array):
    """Compute the Wasserstein distance between two distributions."""
    w = np.empty(p.shape[0])
    for i in range(p.shape[0]):
        w[i] = scipy.stats.wasserstein_distance(p[i, :], q[i, :])
    return w


def gini(p: np.array):
    uni = np.ones(len(p)) / len(p)
    g = (1 - np.sum(p**2)) / (1 - np.sum(uni**2))
    return g


@torch.no_grad()
def torch_get_outputs(model, loader, device, samples=5):
    outputs = torch.empty(0, device=device)
    targets = torch.empty(0, device=device)
    for input, target in tqdm(loader):
        input, target = input.to(device), target.to(device)
        targets = torch.cat((targets, target), dim=0)
        outputs = torch.cat((outputs, model.predict(input, samples)), dim=0)
    return outputs, targets

def task_loss(preds, labels, loss):
    if isinstance(preds, torch.Tensor):
        preds = preds.detach().cpu().numpy()
        labels = labels.detach().cpu().numpy()
        # convert to ints

    if not np.issubdtype(labels.dtype, np.integer):
        labels = labels.astype(int)

    # if the preds has 3 dimensions, average over the third dimension
    if preds.ndim == 3:
        preds = preds.mean(axis=2)

    if loss == "log":
        return np.mean(-np.log2(preds[np.arange(len(labels)), labels] + EPS))
    elif loss == "brier":
       return np.mean(1 - 2 * preds[np.arange(len(labels)), labels] + np.sum(preds ** 2, 1)[:, None])
    elif loss == "01":
        return np.mean((preds.argmax(axis=1) != labels).astype(int))
    elif loss == "spherical":
        return np.mean(1 - preds[np.arange(len(labels)), labels] / np.sqrt(np.sum(preds ** 2, 1)))
    else:
        raise ValueError("Invalid task loss measure")

def printargs(args):
    print("\n" + "=" * 30)
    print("Starting experiment with: ")
    print("=" * 30)
    for key, value in vars(args).items():
        print(f"{key}: {value}")
    print("=" * 30 + "\n")

def torch_reinit(model):
    for layer in model.children():
        if hasattr(layer, 'reset_parameters'):
            layer.reset_parameters()