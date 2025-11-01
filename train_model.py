from cancer_network import CancerNetwork
from cancer_dataset import CancerDataset
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
import torch
import joblib


def train_model(
    csv_name,
    model_path,
    x_scaler_path,
    y_label_path,
    batch_size: int = 128,
    num_epochs: int = 100,
):
    dataset = CancerDataset(
        csv_name,
        fit_scaler=True,
        x_scaler_path=x_scaler_path,
        y_label_path=y_label_path,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = CancerNetwork()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(num_epochs):
        total_loss = 0

        for X, y in loader:
            y = y.unsqueeze(1)
            outputs = model(X)
            loss = criterion(outputs, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch}: loss={total_loss:.4f}")

    torch.save(model.state_dict(), model_path)
