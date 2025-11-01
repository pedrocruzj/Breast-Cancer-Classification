import torch
from cancer_network import CancerNetwork
from cancer_dataset import CancerDataset
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
import joblib


def test_model(csv_name, model_path, scaler_path):
    loader = DataLoader(
        CancerDataset(csv_name, scaler=joblib.load(scaler_path), fit_scaler=False),
        shuffle=False,
    )

    model = CancerNetwork()
    model.load_state_dict(torch.load(model_path))
    model.eval()

    real_values = []
    all_preds = []

    with torch.no_grad():
        for X, y in loader:
            outputs = model(X)
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()

            all_preds.extend(preds.cpu().numpy())
            real_values.extend(y.cpu().numpy())

    cm = confusion_matrix(real_values, all_preds)

    print(f"Confusion matrix: {cm}")
