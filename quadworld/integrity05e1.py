"""Read-only comparison with the stage 02 delivery manifest and prediction receipts."""
from .alarm05 import DATA, read_json, csv_rows, verify, write_json, utc, require
from .score05e1 import ROOT, manifest
from pathlib import Path


def main():
    _, cuts = manifest()
    receipt = read_json(DATA/"delivery_checks.json")
    for name, h in receipt["sha256"].items():
        verify(DATA/name,h)
    tracks = csv_rows(DATA/"splits.csv")
    require(len(tracks)==5000,"V1 count")
    for row in tracks:
        verify(DATA/row["file"],row["sha256"])
    weights = {}
    for family in ("trees","sequence"):
        weights.update(read_json(ROOT/(family+".json"))["weights"])
    for name,h in weights.items():
        verify(Path(name),h)
    result = dict(end=utc(),tracks=len(tracks),files=len(receipt["sha256"]),weights=len(weights),
                  frozen_thresholds=len(cuts),passed=True)
    write_json(ROOT/"v1_integrity.json",result)
    print(result)


if __name__=="__main__":
    main()
