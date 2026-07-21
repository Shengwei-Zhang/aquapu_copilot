"""Generate the deterministic synthetic experiment CSV."""

from pathlib import Path

from backend.services.demo_data import generate_demo_experiments, write_demo_csv

OUTPUT_PATH = Path("data/demo/demo_experiments.csv")


def main() -> None:
    """Generate and write the controlled demonstration dataset."""

    records = generate_demo_experiments()
    write_demo_csv(records, OUTPUT_PATH)
    print(f"Wrote {len(records)} synthetic experiments to {OUTPUT_PATH}.")


if __name__ == "__main__":
    main()
