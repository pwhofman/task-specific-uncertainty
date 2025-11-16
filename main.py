import os
import yaml
import torch
import numpy as np
from tqdm import tqdm
import argparse
import utils
from data import get_data, get_data_ood
import models as mds
import experiments
import constants as const
import uncertainty

def main(args):
    if torch.cuda.is_available():
        if args.rep == 'laplace':
            device = torch.device("cuda:1")
        else:
            device = torch.device(utils.get_best_gpu())

    elif torch.backends.mps.is_available() and not args['uncertainty'] == 'edl':
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.mps.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)

    if args.rep == 'ensemble':
        num_samples = 5
    else:
        num_samples = 20

    if args.exp == 'sp':
        paths = os.listdir("./checkpoints/")
        paths = [s for s in paths if f"{args.data}_{args.base}_{args.rep}" in s]
        if args.rep != "dropout" and len(paths) < const.RUNS:
            raise ValueError("Not enough models")

        res = np.empty((const.RUNS, 50, 3, 3))
        for i in tqdm(range(const.RUNS)):
            _, _, test_loader = get_data(args.data, validate=False, batch_size=128, mode="experiment")
            if args.rep == "dropout":
                model = torch.load("./checkpoints/" + paths[0], map_location=device).to(device)
                print(f"Model {paths[0]} loaded")
            else:
                model = torch.load("./checkpoints/" + paths[i], map_location=device).to(device)
                print(f"Model {paths[i]} loaded")
            if args.rep == 'ensemble':
                for m in model.members:
                    m.eval()
                    m.to(device)
            model.eval()
            outputs, labels = utils.torch_get_outputs(model, test_loader, device, samples=num_samples)
            for j, tl in enumerate(['log', '01', 'brier']):
                for k, ms in enumerate(['log', '01', 'brier']):
                    print(f"Task loss: {tl}, Measure: {ms}")
                    uncertainties = uncertainty.total_uncertainty_original(outputs, ms)
                    r = experiments.selective_prediction(outputs, labels, uncertainties, tl)
                    res[i, :, j, k] = r
        for j, tl in enumerate(['log', '01', 'brier']):
            for k, ms in enumerate(['log', '01', 'brier']):
                np.save(f'./output/{args.exp}_{args.data}_{args.rep}_{args.base}_{ms}_{tl}.npy',
                        res[:, :, j, k])

    elif args.exp == 'ood':
        paths = os.listdir("./checkpoints/")
        paths = [s for s in paths if f"{args.data}_{args.base}_{args.rep}" in s]
        if args.rep != "dropout" and len(paths) < const.RUNS:
            raise ValueError("Not enough models")
        res = []
        for i in tqdm(range(const.RUNS)):
            loader_id, loader_ood = get_data_ood(args.data, args.data_ood)
            if args.rep == "dropout":
                model = torch.load("./checkpoints/" + paths[0], map_location=device).to(device)
                print(f"Model {paths[0]} loaded")
            else:
                model = torch.load("./checkpoints/" + paths[i], map_location=device).to(device)
                print(f"Model {paths[i]} loaded")
            if args.rep == "laplace":
                for field, value in model.la.model.__dict__.items():
                    if isinstance(value, torch.Tensor):
                        setattr(model.la.model, field, value.to(device))
                for field, value in model.la.__dict__.items():
                    if isinstance(value, torch.Tensor):
                        setattr(model.la, field, value.to(device))
            model.eval()
            preds_id, _ = utils.torch_get_outputs(model, loader_id, device, samples=num_samples)
            preds_ood, _ = utils.torch_get_outputs(model, loader_ood, device, samples=num_samples)
            unc_id = uncertainty.epistemic_uncertainty_original(preds_id, args.measure)
            unc_ood = uncertainty.epistemic_uncertainty_original(preds_ood, args.measure)
            r = experiments.out_of_distribution(unc_id, unc_ood)
            res.append(r)
        res = np.array(res)
        np.save(f"./output/{args.exp}_{args.data}_{args.data_ood}_{args.rep}_{args.base}_{args.measure}.npy", res)

    elif args.exp == 'al':
        with open('alconfig.yml', 'r') as file:
            alargs = yaml.safe_load(file)
        res = []
        for _ in tqdm(range(const.RUNS)):
            train_loader, _, test_loader = get_data(args.data, validate=False, batch_size=128, mode="train")
            model = mds.get_model(args.rep,
                                  alargs[args.data]['base'],
                                  alargs[args.data]['classes'])
            r = experiments.active_learning(model,
                                            train_loader,
                                            test_loader,
                                            args.measure,
                                            args.task_loss,
                                            device,
                                            alargs[args.data])
            res.append(r)
        res = np.array(res)
        np.save(f'./output/{args.exp}_{args.data}_{args.rep}_{args.measure}_{args.task_loss}.npy', res)
    else:
        raise ValueError("Invalid experiment name")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, help='Seed for reproducibility')
    parser.add_argument('--exp', type=str, help='Experiment to run')
    parser.add_argument('--data', type=str, help='Dataset to use')
    parser.add_argument('--data_ood', type=str, help='OOD dataset to use', default=None)
    parser.add_argument('--base', type=str, help='Base model to use')
    parser.add_argument('--rep', type=str, help='Uncertainty representation to use')
    parser.add_argument('--measure', type=str, help='Uncertainty measure to use')
    parser.add_argument('--task_loss', type=str, help='Task loss to use', default=None)
    args = parser.parse_args()
    utils.printargs(args)
    main(args)
