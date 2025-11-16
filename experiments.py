import numpy as np
import torch.cuda
import torch.nn as nn
import sklearn.metrics as sm
import uncertainty as unc
import utils
from torch.utils.data import DataLoader, TensorDataset
import sklearn.model_selection as sms
import torch.optim as optim
from tqdm import tqdm
import data
import warnings
warnings.simplefilter("ignore", UserWarning)

def selective_prediction(preds, y, uncs, tloss):
    if isinstance(preds, torch.Tensor):
        preds = preds.cpu().detach().numpy()
        y = y.cpu().detach().numpy()

    portion_vals = np.linspace(0, 1, 50, endpoint=False)
    acc = np.empty(len(portion_vals))

    preds = preds.mean(axis=2)
    for i, portion in enumerate(portion_vals):
        acc_preds, acc_y = unc.remove_rejected(preds, y, portion, uncs)
        acc[i] = utils.task_loss(acc_preds, acc_y, tloss)
    return acc

def out_of_distribution(uncertainties_id, uncertainties_ood):
    labels = np.concatenate((np.zeros(len(uncertainties_id)), np.ones(len(uncertainties_ood))))
    uncertainties = np.concatenate((uncertainties_id, uncertainties_ood))
    auroc = sm.roc_auc_score(labels, uncertainties)
    return auroc

def active_learning(model, train_loader, test_loader, measure, tloss, device, alargs):
    res = []

    initial_samples = alargs['init_samples']
    samples = alargs['samples']
    iterations = alargs['iterations']
    epochs = alargs['epochs']
    bs = alargs['bs']
    lr = alargs['lr']


    X_train, y_train = data.loader_to_tensor(train_loader)

    X_train, X_pool, y_train, y_pool = sms.train_test_split(X_train,
                                                            y_train,
                                                            train_size=initial_samples,
                                                            stratify=y_train)

    for it in tqdm(range(iterations)):
        train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=bs, shuffle=True)


        utils.torch_reinit(model.model)
        model = model.to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

        model.train()
        for epoch in range(epochs):
            for X, y in train_loader:
                X, y = X.to(device), y.to(device)
                optimizer.zero_grad()
                y_pred = model(X)
                loss = criterion(y_pred, y)
                loss.backward()
                optimizer.step()
            scheduler.step()
        model.eval()

        preds, labels = utils.torch_get_outputs(model, test_loader, device, 20)
        preds = preds.cpu().numpy()
        labels = labels.cpu().numpy()
        labels = labels.astype(int)
        test_loss = utils.task_loss(preds.mean(axis=2), labels, tloss)
        res.append((X_train.shape[0], test_loss))

        pool_loader = DataLoader(TensorDataset(X_pool, y_pool), batch_size=1000, shuffle=False)
        preds, _ = utils.torch_get_outputs(model, pool_loader, device, 20)
        preds = preds.cpu().numpy()
        eus = unc.epistemic_uncertainty_original(preds, measure)
        # sort pool array by uncertainty
        indices = np.argsort(eus)
        X_pool = X_pool[indices]
        y_pool = y_pool[indices]
        # add the most uncertain to the training set
        X_train = torch.cat((X_train, X_pool[-samples:]))
        y_train = torch.cat((y_train, y_pool[-samples:]))
        # remove them from the pool
        X_pool = X_pool[:-samples]
        y_pool = y_pool[:-samples]

    return res

