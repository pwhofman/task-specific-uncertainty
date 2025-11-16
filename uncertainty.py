import numpy as np
import torch
from scipy.stats import entropy

EPS = 1e-25

def total_uncertainty_original(probs, measure):
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().cpu().numpy()
    if measure == 'entropy':
        tu = entropy(probs.mean(axis=2), axis=1, base=2)
        return tu
    elif measure == 'log':
        loss = lambda probs: -np.log2(probs.mean(axis=2) + EPS)
    elif measure == 'brier':
        loss = lambda probs: 1 - 2 * probs.mean(axis=2) + np.sum(probs.mean(axis=2) ** 2, 1)[:, None]
    elif measure == '01':
        loss = lambda probs: (probs.mean(axis=2) != np.max(probs.mean(axis=2), 1)[:, None]).astype(int)
    else:
        raise ValueError("Invalid uncertainty measure")
    l = loss(probs)
    tu = np.sum(np.mean(probs, -1)*l,-1)
    return tu

def aleatoric_uncertainty_original(probs, measure):
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().cpu().numpy()
    if measure == 'entropy':
        au = entropy(probs, axis=1, base=2)
        au = np.mean(au, axis=1)
        return au
    elif measure == 'log':
        loss = lambda probs: -np.log2(probs + EPS)
    elif measure == 'brier':
        loss = lambda probs: 1 - 2 * probs + np.sum(probs ** 2, 1)[:, None, :]
    elif measure == '01':
        loss = lambda probs: (probs != np.max(probs, 1)[:, None, :]).astype(int)
    else:
        raise ValueError("Invalid uncertainty measure")
    l = loss(probs)
    au = np.sum(np.mean(probs*l,-1),-1)
    return au

def epistemic_uncertainty_original(probs, measure):
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().cpu().numpy()
    if measure == 'entropy':
        probs_mean = np.mean(probs, axis=2)
        probs_mean = np.repeat(np.expand_dims(probs_mean, 2), repeats=probs.shape[2], axis=2)
        eu = entropy(probs, probs_mean, axis=1, base=2)
        eu = np.mean(eu, axis=1)
        return eu
    elif measure == 'log':
        loss = lambda probs: -np.log2(probs + EPS)
    elif measure == 'brier':
        loss = lambda probs: 1 - 2 * probs + np.sum(probs ** 2, 1)[:, None, :] if probs.ndim == 3 else 1 - 2 * probs + np.sum(probs ** 2, 1)[:, None]
    elif measure == '01':
        loss = lambda probs: (probs != np.max(probs, 1)[:, None, :]).astype(int) if probs.ndim == 3 else (probs != np.max(probs, 1)[:, None]).astype(int)
    else:
        raise ValueError("Invalid uncertainty measure")
    l = loss(probs)
    l_mean = loss(probs.mean(axis=2))
    # compute the divergence term under the expectation of probs
    eu = -np.sum(np.mean(probs*l,-1) - np.mean(probs,-1)*l_mean,-1)
    return eu


def total_uncertainty_entropy(probs):
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().numpy()
    t_u = entropy(np.mean(probs, axis=2), axis=1, base=2) / np.log2(probs.shape[1])
    return t_u


def epistemic_uncertainty_entropy(probs):
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().numpy()
    mean_probs = np.mean(probs, axis=2)
    mean_probs = np.repeat(np.expand_dims(mean_probs, 2), repeats=probs.shape[2], axis=2)
    mean_probs = np.clip(mean_probs, 1e-25, 1)
    probs = np.clip(probs, 1e-25, 1)
    e_u = entropy(probs, mean_probs, axis=1, base=2) / np.log2(probs.shape[1])
    e_u = np.mean(e_u, axis=1)
    return e_u


def aleatoric_uncertainty_entropy(probs):
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().numpy()
    a_u = entropy(probs, axis=1, base=2) / np.log2(probs.shape[1])
    a_u = np.mean(a_u, axis=1)
    return a_u


def remove_rejected(y_pred, y_true, reject_portion, uncertainties):
    if reject_portion == 0:
        return y_pred, y_true
    num = int(y_pred.shape[0] * reject_portion)
    indices = np.argsort(uncertainties)
    y_pred = y_pred[indices]
    y_true = y_true[indices]
    y_pred = y_pred[:-num]
    y_true = y_true[:-num]
    return y_pred, y_true


def remove_random(y_pred, y_true, reject_portion):
    if reject_portion == 0:
        return y_pred, y_true
    num = int(y_pred.shape[0] * reject_portion)
    indices = np.random.permutation(y_pred.shape[0])
    y_pred = y_pred[indices]
    y_true = y_true[indices]
    y_pred = y_pred[:-num]
    y_true = y_true[:-num]
    return y_pred, y_true

def remove_incorrect(y_pred, y_true, reject_portion):
    if reject_portion == 0:
        return y_pred, y_true
    num = int(y_pred.shape[0] * reject_portion)
    indices = np.argsort(y_pred != y_true)
    y_pred = y_pred[indices]
    y_true = y_true[indices]
    y_pred = y_pred[:-num]
    y_true = y_true[:-num]
    return y_pred, y_true

