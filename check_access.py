"""Verify LanceDB can open the hive-mind store on GCS via ADC."""

import os

import lancedb

URI = os.environ.get("HIVEMIND_URI", "/mnt/projects/Deathstar-Lakehouse/lance/Hivemind")


def main() -> None:
    db = lancedb.connect(URI)
    tables = sorted(db.list_tables())
    print(f"Connected: {URI}")
    print(f"Tables ({len(tables)}):")
    for t in tables:
        try:
            tbl = db.open_table(t)
            n = tbl.count_rows()
            schema_summary = ", ".join(f.name for f in tbl.schema)
            print(f"  - {t}: rows={n} | fields=[{schema_summary[:120]}]")
        except Exception as e:
            print(f"  - {t}: ERROR opening: {e!r}")


if __name__ == "__main__":
    main()
