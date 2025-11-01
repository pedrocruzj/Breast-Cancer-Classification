from train_model import train_model
from test_model import test_model
from argparse import ArgumentParser
from run_model import run_model
import json


def main():
    model_path = "model/model.pth"
    train_csv_name = "data/train.csv"
    test_csv_name = "data/test.csv"
    scaler_path = "model/x_scaler.pkl"
    y_label_path = "model/y_label_encodes.pkl"

    parser = ArgumentParser()
    parser.add_argument("action", choices=["train", "test", "run"])
    parser.add_argument("--data", help="Use with run")
    args = parser.parse_args()

    if args.action == "train":
        train_model(train_csv_name, model_path, scaler_path, y_label_path)
    elif args.action == "test":
        test_model(test_csv_name, model_path, scaler_path)
    else:
        data = json.loads(args.data)
        run_model([data], model_path)


if __name__ == "__main__":
    main()
