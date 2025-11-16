import yaml
import torch
import torch.optim as optim
import torch.nn.functional as F
import models as mds
from tqdm import tqdm
import data
import datetime
import utils
import dill
import pickle

def main(args):
    time = datetime.datetime.now().strftime("%d-%m@%H:%M")

    if torch.cuda.is_available():
        device = torch.device(utils.get_best_gpu())
    elif torch.backends.mps.is_available() and not args["unc"] == "edl":
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Training with following config:", args, "on device:", device)
    train_loader, val_loader, test_loader = data.get_data(args['data'],
                                                          validate=args['validate'],
                                                          batch_size=args['bs'],
                                                          portion=args['portion'])

    num_classes = args['num_classes']

    if args['unc'] == 'ensemble':
        num_members = args['num_members']
        ensemble = mds.Ensemble(num_classes=num_classes)
    else:
        num_members = 1

    for _ in tqdm(range(num_members), desc='Members'):
        model = mds.get_model(args['unc'], args['base'], num_classes).to(device)

        optimizer = optim.SGD(model.parameters(), lr=args["lr"], weight_decay=args["wd"], momentum=0.9)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args["epochs"])
        print("Starting training")
        for epoch in tqdm(range(args["epochs"]), desc="Epochs"):
            model.train()
            running_loss = 0
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = F.cross_entropy(outputs, targets)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() / len(train_loader)
            print(f"Running loss: {running_loss}")
            scheduler.step()
            if args['validate'] and True:
                with torch.no_grad():
                    model.eval()
                    val_loss = 0
                    for inputs, targets in val_loader:
                        inputs, targets = inputs.to(device), targets.to(device)
                        outputs = model(inputs)
                        val_loss += F.cross_entropy(outputs, targets)
                    val_loss /= len(val_loader)
                    print(f"Validation loss: {val_loss.item()}")
                    if args['unc'] == 'laplace':
                        val_acc = utils.accuracy(model.model, val_loader, device)
                    else:
                        val_acc = utils.accuracy(model, val_loader, device)
                    print(f"Validation accuracy: {val_acc}")
        print("Finished training")
        model.eval()

        if args['unc'] == 'laplace':
            test_acc = utils.accuracy(model.model, test_loader, device)
        else:
            test_acc = utils.accuracy(model, test_loader, device)
        print(f"Test accuracy: {test_acc}")
        if args['unc'] == 'laplace':
            print("Fitting Laplace approximation")
            model.fit(train_loader)
            print("Finished fitting LA")
            outputs, targets = utils.torch_get_outputs(model, test_loader, device, samples=20)
            la_acc = (outputs.mean(axis=2).argmax(axis=1) == targets).sum().item() / len(targets)
            print(f"LA accuracy: {la_acc}")
        if args['unc'] == 'ensemble':
            ensemble.members.append(model)

    torch.save(ensemble if args['unc'] == 'ensemble' else model,
               f"./checkpoints/{args['data']}_{args['base']}_{args['unc']}_{int(100*args['portion'])}_{time}.pt",
               pickle_module=dill if args['unc'] == 'laplace' else pickle)


if __name__ == "__main__":
    with open("trainconfig.yml", "r") as file:
        args = yaml.safe_load(file)
    main(args)
