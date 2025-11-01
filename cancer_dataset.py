from torch.utils.data import Dataset
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import torch


class CancerDataset(Dataset):

    def __init__(
        self,
        csv_name,
        scaler=None,
        fit_scaler: bool = False,
        x_scaler_path="model/x_scaler.pkl",
        y_label_path="model/y_label_encodes.pkl",
    ) -> None:
        self.data = pd.read_csv(csv_name)
        self.data = self.data.drop(columns=["Unnamed: 32", "id"])

        y = self.data["diagnosis"]
        le = LabelEncoder()
        y = le.fit_transform(y)
        joblib.dump(le, y_label_path)

        self.y = torch.tensor(y, dtype=torch.float32)
        X = self.data.drop(columns=["diagnosis"])

        if scaler is None:
            scaler = StandardScaler()

        if fit_scaler:
            X = scaler.fit_transform(X.values)
            joblib.dump(scaler, x_scaler_path)
        else:
            X = scaler.transform(X.values)

        self.X = torch.tensor(X, dtype=torch.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index) -> tuple:
        return self.X[index], self.y[index]
