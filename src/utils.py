import json
import os
import random
import time
from contextlib import contextmanager
from datetime import datetime

import numpy as np
import torch


def create_directories(paths):
    for path in paths:
        os.makedirs(path, exist_ok=True)


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_dataframe(df, path):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    df.to_csv(path, index=False)


def log_message(msg):
    timestamp = datetime.now().isoformat()
    print(f"[{timestamp}] {msg}")


@contextmanager
def timer(description):
    start = time.time()
    yield
    end = time.time()
    log_message(f"{description} completed in {end - start:.2f}s")
