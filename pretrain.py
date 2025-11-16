import yaml
import torch
import models as mds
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

    train_loader, val_loader, test_loader = data.get_data(args['data'],
                                                          validate=args['validate'],
                                                          batch_size=args['bs'],
                                                          portion=args['portion'])

    num_classes = args['num_classes']

    model = mds.get_model(args['unc'], args['base'], num_classes).to(device)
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

    torch.save(model, f"./checkpoints/{args['data']}_{args['base']}_{args['unc']}_{int(100*args['portion'])}_{time}.pt",
               pickle_module=dill if args['unc'] == 'laplace' else pickle)


if __name__ == "__main__":
    with open("pretrainconfig.yml", "r") as file:
        args = yaml.safe_load(file)
    main(args)
