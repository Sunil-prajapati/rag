"""Creates the tables. Run it with: python -m app.init_db"""

from app.config import ROOT
from app.db import connect


def main() -> None:
    sql = (ROOT / "db" / "schema.sql").read_text(encoding="utf-8")
    # Leaving the "with" block without an error saves (commits) the changes
    with connect(with_vector=False) as conn:
        conn.execute(sql)
    print("Tables are ready: documents, chunks")


if __name__ == "__main__":
    main()
