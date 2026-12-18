"""Rehydrate frozen panels in build/live, never in the archived score tree."""

import argparse
from pathlib import Path
import json, shutil, hashlib, sys, tempfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "experiments"
DEST = ROOT / "build/live"
ORACLE = SRC / "environment_1215/oracle_1216"
sys.path.insert(0, str(ORACLE / "sql"))
import panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data",
        type=Path,
        help="WikiSQL folder with dev/test db, jsonl and tables.jsonl",
    )
    args = parser.parse_args()
    if DEST.exists():
        raise FileExistsError(
            f"Preserve existing runs; move {DEST} before preparing another run"
        )
    DEST.parent.mkdir(exist_ok=True)
    hashes = {
        "dev": "ca0d90c5abe01dc3c814c98a353255c993b0c850870918a865186c7b7edd7d68",
        "confirm": "34c57075aff64f3f256b8cb3705c044bad8b7e05cd9dbcbc86c2a96226cd832e",
    }
    with tempfile.TemporaryDirectory(dir=DEST.parent) as temp:
        temp = Path(temp)
        live = temp / "live"
        env = live / "environment_1215"
        h3 = env / "oracle_1216/h3"
        for relative in [
            "environment_1215/stage8b",
            "environment_1215/oracle_1216/h3",
            "pilot_1214/vendor",
        ]:
            shutil.copytree(
                SRC / relative,
                live / relative,
                ignore=shutil.ignore_patterns("runs", "__pycache__", "*.csv"),
            )
        panel.root = temp
        (temp / "data").symlink_to(args.data.resolve(), target_is_directory=True)
        shutil.copyfile(ORACLE / "sql/inventory.csv", temp / "inventory.csv")
        for split, name in [("dev", "dev"), ("test", "confirm")]:
            pool = {r["info"]["idx"]: r for r in panel.make(split)}
            target = h3 / (name + ".jsonl")
            rows = [pool[r["info"]["idx"]] for r in panel.rows(target)]
            data = "".join(
                json.dumps(r, ensure_ascii=False) + "\n" for r in rows
            ).encode()
            if hashlib.sha256(data).hexdigest() != hashes[name]:
                raise ValueError(
                    f"Unexpected {name} panel, check WikiSQL version and input checksums"
                )
            target.write_bytes(data)
            if split == "dev":
                # Task.__init__ expects bare entries. The runner then supplies the selected split.
                (env / "stage8b/standard.jsonl").write_text(
                    "".join(json.dumps(r["entry"]) + "\n" for r in rows)
                )
            print(name, len(rows), "SHA256 OK")
        live.rename(DEST)
    print("Prepared", DEST)


if __name__ == "__main__":
    main()
