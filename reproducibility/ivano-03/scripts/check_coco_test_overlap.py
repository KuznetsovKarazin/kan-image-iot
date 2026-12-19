import argparse
import logging
from pathlib import Path
from time import perf_counter, time_ns

from compare_image_ids import ID_METHODS, compare_image_ids, load_annotations
from compare_images import compare_images, write_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Check a prepared image set against the historical VWW splits.")
    parser.add_argument("left", type=Path)
    parser.add_argument("historical", type=Path, help="Historical VWW directory containing val, train and test.")
    parser.add_argument("results", type=Path, help="Parent directory for timestamped overlap reports.")
    parser.add_argument("--annotations", type=Path, default=Path("data/processed/vww/annotations"))
    parser.add_argument("--split", help="Historical splits to check (default: all three).", choices=("val", "train", "test"), nargs="+", default=("val", "train", "test"))
    parser.add_argument("--left-set", help="Label for the left image set (default: candidate).", choices=("candidate", "test"), default="candidate")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    annotations = load_annotations(args.annotations)
    run_dir = args.results / str(time_ns())
    run_dir.mkdir(parents=True, exist_ok=False)
    logging.info("Writing overlap reports to %s", run_dir)
    for split in args.split:
        logging.info("Checking overlap against %s", split)
        start = perf_counter()
        historical = args.historical / split
        sha_report = compare_images(args.left, historical)
        if not sha_report["left_count"] or not sha_report["right_count"]:
            parser.error(f"No images found on at least one side of the {split} comparison")
        sha_report["left_set"] = args.left_set
        reports = [compare_image_ids(args.left, historical, annotations, method) for method in ID_METHODS]
        reports.append(sha_report)

        pairs = {}
        coverage = {}
        for report in reports:
            method = report["method"]
            left_checked = report.get("left_checked", report["left_count"])
            right_checked = report.get("right_checked", report["right_count"])
            coverage[method] = {"left_checked": left_checked, "right_checked": right_checked}
            if left_checked != report["left_count"] or right_checked != report["right_count"]:
                logging.warning("%s against %s: partial ID coverage (%d/%d left, %d/%d right)",
                                method, split, left_checked, report["left_count"], right_checked, report["right_count"])
            for match in report["matches"]:
                pair = (match["left"], match["right"])
                pairs.setdefault(pair, []).append(method)

        combined = {key: value for key, value in sha_report.items() if key not in ("method", "matches", "match_count")}
        combined["methods"] = list(coverage)
        combined["coverage"] = coverage
        combined["match_count"] = len(pairs)
        combined["matches"] = [
            {"left": left, "right": right, "matched_by": methods}
            for (left, right), methods in sorted(pairs.items())
        ]
        left_name = "historical-test" if args.left_set == "test" else args.left_set
        pair_dir = run_dir / f"{left_name}-vs-{split}"
        pair_dir.mkdir()
        path = pair_dir / f"coco-{args.left_set}-vs-{split}.json"
        write_report(combined, path)
        log = logging.warning if pairs else logging.info
        log("%s: %d distinct match pairs in %.2f s. Report: %s",
            split, len(pairs), perf_counter() - start, path)


if __name__ == "__main__":
    main()
