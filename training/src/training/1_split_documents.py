import argparse
import sys

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from log_setup import setup_logging
from pipeline_data import MODEL_GROUPS, SPLIT_DIR, load_records, split_file


def split_documents(documents: list[dict], folds: int, seed: int) -> pd.DataFrame:
    frame = pd.DataFrame({
        "id": [record["id"] for record in documents],
        "source": [record["source"] for record in documents],
        "layout_id": [record["layout_id"] for record in documents],
    })
    outer = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    train_index, test_index = next(outer.split(frame, frame["source"], frame["layout_id"]))
    frame["subset"] = "train"
    frame.loc[test_index, "subset"] = "test"
    frame["fold"] = -1
    train = frame.loc[train_index]
    inner = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (_, validation_index) in enumerate(inner.split(train, train["source"], train["layout_id"])):
        frame.loc[train.index[validation_index], "fold"] = fold
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    log = setup_logging(__file__)

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    document_types = [document_type for members in MODEL_GROUPS.values() for document_type in members]
    try:
        for document_type in document_types:
            frame = split_documents(load_records(document_type), args.folds, args.seed)
            target = split_file(document_type)
            frame.to_csv(target, index=False)
            test = frame[frame["subset"] == "test"]
            log.info(f"{document_type}: {len(frame)} Dokumente, Test {len(test)} Dokumente aus "
                     f"{test['layout_id'].nunique()} Vorlagen -> {target}")
    except FileNotFoundError as error:
        log.error(str(error))
        sys.exit(1)


if __name__ == "__main__":
    main()
