
import argparse

import pandas as pd
import matplotlib.pyplot as plt


STATE_VALUES = {
    "empty": 0,
    "low": 1,
    "medium": 2,
    "full": 3
}


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv",
        required=True
    )

    parser.add_argument(
        "--output",
        default="health_timeline.png"
    )

    parser.add_argument(
        "--raw",
        action="store_true"
    )

    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    suffix = (
        "raw" if args.raw else "state"
    )

    p1 = df[
        f"p1_{suffix}"
    ].map(STATE_VALUES)

    p2 = df[
        f"p2_{suffix}"
    ].map(STATE_VALUES)

    plt.figure(figsize=(15, 5))

    plt.step(
        df["timestamp_s"],
        p1,
        where="post",
        label="Player 1"
    )

    plt.step(
        df["timestamp_s"],
        p2,
        where="post",
        label="Player 2",
        linestyle="--"
    )

    plt.yticks(
        [0, 1, 2, 3],
        ["Empty", "Low", "Medium", "Full"]
    )

    plt.xlabel("Tempo (segundos)")
    plt.ylabel("Estado da vida")

    plt.title(
        "Guilty Gear Strive - Health Timeline"
    )

    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        args.output,
        dpi=150
    )

    plt.show()


if __name__ == "__main__":
    main()
