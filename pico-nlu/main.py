from helpers import *
import json
from Vocab import *


def main():
    data = load_data(BASE_DIR / "training_data.csv")
    print(len(data))                  # 52
    print(data[0])

    return 0
if __name__ == "__main__":
    main()