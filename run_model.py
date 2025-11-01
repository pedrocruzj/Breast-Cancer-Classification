import torch
import joblib
from cancer_network import CancerNetwork


def run_model(inputs, model_path: str):
    model = CancerNetwork()
    model.load_state_dict(torch.load(model_path))

    scaler = joblib.load("model/x_scaler.pkl")
    le = joblib.load("model/y_label_encodes.pkl")

    inputs = torch.tensor(scaler.transform(inputs), dtype=torch.float32)

    model.eval()

    with torch.no_grad():
        output = model(inputs)
        prob = torch.sigmoid(output).item()
        pred = le.inverse_transform([int(prob > 0.5)])[0]

        print(f"Prob: {prob}")
        print(f"Pred: {pred}")
