# xor.py: rebuild the Tutorial 2 XOR pipeline from memory.
# Fill in every TODO. You MAY look up the PyTorch docs (pytorch.org/docs).
# You may NOT scroll through the tutorial's code.
# Stuck for more than 10 min on one part? Peek at ONLY that part, close it, then write it yourself.

import torch
import torch.nn as nn
import torch.utils.data as data
from tqdm import tqdm


# ---------------------------------------------------------------
# PART 0: SETUP
# ---------------------------------------------------------------
torch.manual_seed(42)
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


# ---------------------------------------------------------------
# PART 1: DATA (what the model learns from)
# ---------------------------------------------------------------
class XORDataset(data.Dataset):
    def __init__(self, size, std=0.1):
        # TODO: make `size` random points, each coordinate 0 or 1
        self.size = size
        self.std = std
        self.data = torch.randint(low=0, high=2, size=(self.size, 2), dtype=torch.float32)
        # TODO: label = 1 if exactly one coordinate is 1 (XOR), else 0
        self.label = (self.data.sum(dim=1) == 1).to(torch.long)
        self.data += self.std * torch.randn(self.data.shape)

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        # TODO: return (point, label) for sample number `idx`
        data_point = self.data[idx]
        data_label = self.label[idx]
        return data_point, data_label

# ---------------------------------------------------------------
# PART 2: MODEL (2 inputs -> 4 hidden, tanh -> 1 output)
# ---------------------------------------------------------------
class SimpleClassifier(nn.Module):
    def __init__(self, num_inputs, num_hidden, num_outputs):
        super().__init__()
        # TODO: create the layers (two nn.Linear and one tanh)
        self.linear1 = nn.Linear(num_inputs, num_hidden)
        self.tanh = nn.Tanh()
        self.linear2 = nn.Linear(num_hidden, num_outputs)

    def forward(self, x):
        # TODO: pass x through the layers and return the output (a logit, no sigmoid here)
        x = self.linear1(x)
        x = self.tanh(x)
        x = self.linear2(x)
        return x


# ---------------------------------------------------------------
# PART 3: TRAINING (the 5-step loop)
# ---------------------------------------------------------------
def train_model(model, optimizer, loader, loss_fn, num_epochs=100):
    model.train()
    for epoch in tqdm(range(num_epochs)):
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            preds = model(x)
            preds = preds.squeeze(dim=1)
            loss = loss_fn(preds, y.float())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()



# ---------------------------------------------------------------
# PART 4: EVALUATION (accuracy on unseen data)
# ---------------------------------------------------------------
def eval_model(model, loader):
    model.eval()
    true_preds = 0.0
    num_preds = 0.0
    with torch.no_grad():
        for x, y in loader:

            x, y = x.to(device), y.to(device)
            preds = model(x)
            preds = preds.squeeze(dim=1)
            preds = torch.sigmoid(preds)
            pred_y = (preds >= 0.5).long()
            true_preds += (pred_y == y).sum()
            num_preds += y.shape[0]

    acc = true_preds / num_preds
    return(f"Accuracy of the model: {100.0*acc:4.2f}%")



# ---------------------------------------------------------------
# PART 5: MAIN (wire everything together)
# ---------------------------------------------------------------
if __name__ == "__main__":
    # Data: separate datasets, so we test on points the model never saw
    train_dataset = XORDataset(size=2500)
    test_dataset = XORDataset(size=500)
    train_loader = data.DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = data.DataLoader(test_dataset, batch_size=128, shuffle=False)

    # Model, loss and optimizer
    model = SimpleClassifier(num_inputs=2, num_hidden=4, num_outputs=1).to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    # Train
    train_model(model, optimizer, train_loader, loss_fn, num_epochs=100)

    # Save only the weights
    torch.save(model.state_dict(), "xor_model.pt")

    # Load the weights into a brand new model with the same architecture
    new_model = SimpleClassifier(num_inputs=2, num_hidden=4, num_outputs=1).to(device)
    new_model.load_state_dict(torch.load("xor_model.pt", map_location=device))

    # Evaluate the new model
    print(eval_model(new_model, test_loader))
