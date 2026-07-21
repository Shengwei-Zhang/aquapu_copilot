"""Seed SQLite with normalized synthetic experiment records."""

from sqlmodel import Session

from backend.core.database import get_engine, init_db
from backend.services.demo_data import generate_demo_experiments
from backend.services.demo_seed import seed_demo_experiments


def main() -> None:
    """Create tables and idempotently seed deterministic demo records."""

    engine = get_engine()
    init_db(engine)
    with Session(engine) as session:
        inserted, skipped = seed_demo_experiments(session, generate_demo_experiments())
    print(f"Demo seed complete: inserted={inserted}, skipped={skipped}.")


if __name__ == "__main__":
    main()
