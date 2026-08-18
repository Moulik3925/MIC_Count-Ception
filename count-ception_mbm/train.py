import argparse
import torch

from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import transforms
from utils.dataset import MBM
from model import ModelCountception
import numpy as np
import matplotlib.pyplot as plt

from tqdm import tqdm
import os
parser = argparse.ArgumentParser(description='PyTorch Sealion count training')
parser.add_argument('--pkl-file', default="utils/MBM-dataset.pkl", type=str, help='path to pickle file.')
parser.add_argument('--batch-size', default=2, type=int, help='the batch size for training.')
parser.add_argument('--epochs', default=1000, type=int, help='total number of training epochs.')
parser.add_argument('--lr', default=0.001, type=float, help='learning rate.')
parser.add_argument('--lambd', default=0.1, type=float, help='lambda for the count loss.')

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    lambd = args.lambd
    train_dataset = MBM(pkl_file=args.pkl_file, transform=transforms.Compose([transforms.ToTensor()]), mode='train')
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=8)

    val_dataset = MBM(pkl_file=args.pkl_file, transform=transforms.Compose([transforms.ToTensor()]), mode='valid')
    val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=True, num_workers=8)

    criterion = nn.SmoothL1Loss()
    # criterion = nn.L1Loss()
    model = ModelCountception().to(device)
    solver = optim.Adam(model.parameters(), lr=args.lr)
    folder = f"checkpoints_Huber_lambda_{lambd}"

# 2. make sure it exists (no error if it already does)
    os.makedirs(folder, exist_ok=True)
    for epoch in range(args.epochs):
        for idx, (input, target, target_count) in enumerate(train_dataloader):
            input = input.to(device)
            target = target.to(device)
            # if idx == 0:
            #     plt.imsave(f"input_epoch_{epoch}_batch_{idx}.png", input[0, 0].cpu().numpy())
            #     plt.show()
            #     plt.imsave(f"target_epoch_{epoch}_batch_{idx}.png", target[0, 0].cpu().numpy())
            #     plt.show()

            output = model.forward(input)
            patch_size = 32
            ef = ((patch_size / 1) ** 2.0)
            output_count = (output.detach().cpu().numpy() / ef).sum(axis=(2, 3))
            # print("output_count", output_count)
            target_count = target_count.data.cpu().numpy()
            # print("target_count", target_count)
            loss = criterion(output, target) + lambd * np.mean(abs(output_count - target_count))

            # Zero grad
            model.zero_grad()
            loss.backward()
            solver.step()

        # with torch.no_grad():
        #     val_loss = []
        #     count_loss = []
        #     patch_size = 32
        #     ef = ((patch_size / 1) ** 2.0)
        #     for idx, (input, target, target_count) in enumerate(val_dataloader):
        #         input = input.to(device)
        #         target = target.to(device)
        #         output = model.forward(input)
        #         val_loss.append(criterion(output, target).data.cpu().numpy())
        #         output_count = (output.cpu().numpy() / ef).sum(axis=(2, 3))
        #         target_count = target_count.data.cpu().numpy()
        #         count_loss.append(abs(output_count - target_count)[0][0])
            
        #     print("Epoch", epoch, "- Validation Loss:", np.mean(val_loss))
        #     # print(count_loss)
        #     count_loss = np.array(count_loss)

        #     print("Epoch", epoch, "- Validation Count Loss:", np.mean(count_loss))
        
        if (epoch+1) % 50 == 0:
            state = {'model_weights': model.state_dict()}
            # torch.save(state, "checkpoints_Huber/after_{0}_epochs.model".format(epoch))
            filename = os.path.join(folder, f"after_{epoch}_epochs.model")
            torch.save(state, filename)

if __name__ == '__main__':
    main()
