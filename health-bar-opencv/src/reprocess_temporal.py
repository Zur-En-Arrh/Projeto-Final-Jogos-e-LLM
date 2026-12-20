
import argparse
import json
from pathlib import Path

import pandas as pd

from temporal_filter import TemporalFilter


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--csv", required=True)

    parser.add_argument(
        "--config",
        default="config/tracking.json"
    )

    parser.add_argument(
        "--output",
        default="output/health_filtered.csv"
    )

    args = parser.parse_args()

    config = json.loads(
        Path(args.config).read_text(
            encoding="utf-8"
        )
    )

    df = pd.read_csv(args.csv)

    df = df.sort_values(
        "timestamp_s"
    ).reset_index(drop=True)

    for player in ["p1", "p2"]:

        temporal_filter = TemporalFilter(
            config["temporal"]
        )

        states = []

        for _, row in df.iterrows():

            state = temporal_filter.update(
                label=row[f"{player}_raw"],
                confidence=float(
                    row[f"{player}_confidence"]
                ),
                timestamp=float(
                    row["timestamp_s"]
                )
            )

            states.append(state)

        # Preservar o resultado do filtro anterior.

        df[f"{player}_state_old"] = (
            df[f"{player}_state"]
        )

        df[f"{player}_state"] = states

        changed = (
            df[f"{player}_state_old"]
            != df[f"{player}_state"]
        ).sum()

        print(f"\n{player.upper()}")
        print(f"Frames modificados: {changed}")

        print(
            df[f"{player}_state"]
            .value_counts()
        )

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(output, index=False)

    print(f"\nArquivo salvo: {output}")


if __name__ == "__main__":
    main()
