import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable, NamedTuple


REQUIRED_COLUMNS = ("frameNum", "carId", "carCenterX", "carCenterY", "laneId")
OUTPUT_COLUMNS = ("scenarioId", "sourceFile", "carId", "frameNum", "carCenterX", "carCenterY")
GROUP_SIZE = 6


class _Vehicle(NamedTuple):
    car_id: int
    x: float
    y: float
    lane_ok: bool
    start: int


def normalize_lane(value):
    try:
        return str(int(value))
    except (TypeError, ValueError, OverflowError):
        return str(value).strip()


def _eligible_frames(df, lane_ok, min_len, strict_lane, stride):
    valid = ~df.duplicated(["carId", "frameNum"], keep=False)
    if strict_lane:
        valid &= lane_ok
    new_run = df["carId"].ne(df["carId"].shift()) | df["frameNum"].diff().ne(1)
    run_id = (new_run | ~valid).cumsum()
    eligible = valid & run_id.eq(run_id.shift(1 - min_len))
    starts = df.loc[eligible, ["frameNum", "carId", "carCenterX", "carCenterY"]]
    for i, (_, frame) in enumerate(starts.groupby("frameNum", sort=True)):
        if i % stride or len(frame) < GROUP_SIZE:
            continue
        yield [
            _Vehicle(car, float(x), float(y), lane_ok.at[row], row)
            for row, _, car, x, y in frame.itertuples(name=None)
        ]


def _neighbors(grid, anchor, radius, cell_size):
    left = math.floor((anchor.x - radius) / cell_size)
    right = math.floor((anchor.x + radius) / cell_size)
    bottom = math.floor((anchor.y - radius) / cell_size)
    top = math.floor((anchor.y + radius) / cell_size)
    candidates = []
    for ix in range(left, right + 1):
        for iy in range(bottom, top + 1):
            for car in grid.get((ix, iy), ()):
                dx, dy = car.x - anchor.x, car.y - anchor.y
                distance = dx * dx + dy * dy
                if distance <= radius * radius:
                    candidates.append((distance, car))
    candidates.sort(key=lambda pair: pair[0])
    return candidates


def _groups(vehicles, used, r0, rmax, alpha, kcand):
    grid = defaultdict(list)
    for car in vehicles:
        cell = (math.floor(car.x / r0), math.floor(car.y / r0))
        grid[cell].append(car)

    for anchor in vehicles:
        if anchor.car_id in used or not anchor.lane_ok:
            continue
        radius = r0
        group = {anchor.car_id: anchor}
        while radius <= rmax:
            for _, car in _neighbors(grid, anchor, radius, r0)[:kcand]:
                if car.lane_ok and car.car_id not in used:
                    group[car.car_id] = car
                if len(group) == GROUP_SIZE:
                    break
            if len(group) == GROUP_SIZE:
                used.update(group)
                yield [group[car_id] for car_id in sorted(group)]
                break
            radius *= alpha


def extract_scenarios_from_file(
    df,
    source_label: str,
    allowed_lanes: Iterable[str],
    min_len: int = 300,
    r0: float = 40.0,
    rmax: float = 100.0,
    alpha: float = 1.25,
    kcand: int = 20,
    stride: int = 1,
    strict_lane: bool = True,
    scenario_start_index: int = 1,
):
    missing = [name for name in REQUIRED_COLUMNS if name not in df]
    if missing:
        raise ValueError(f"Missing required columns {missing}")
    if min_len < 1 or stride < 1 or kcand < 1:
        raise ValueError("min_len, stride and kcand must be positive.")
    if not 0 < r0 <= rmax or not math.isfinite(rmax):
        raise ValueError("Expected finite radii with 0 < r0 <= rmax.")
    if not math.isfinite(alpha) or alpha <= 1:
        raise ValueError("The radius growth factor must be greater than one.")
    lanes = {normalize_lane(lane) for lane in allowed_lanes}
    if not lanes:
        raise ValueError("Provide at least one lane ID.")

    df = df.astype({"frameNum": int, "carId": int})
    df = df.sort_values(["carId", "frameNum"], ignore_index=True)
    lane_ok = df["laneId"].map(normalize_lane).isin(lanes)
    used = set()
    scenario_id = scenario_start_index
    rows = []
    ids = []
    for vehicles in _eligible_frames(df, lane_ok, min_len, strict_lane, stride):
        for group in _groups(vehicles, used, r0, rmax, alpha, kcand):
            for car in group:
                rows.extend(range(car.start, car.start + min_len))
            ids.extend([scenario_id] * (GROUP_SIZE * min_len))
            scenario_id += 1

    if not rows:
        return df.reindex(index=[], columns=OUTPUT_COLUMNS[:4]), scenario_id

    result = df.iloc[rows].reset_index(drop=True)
    result["scenarioId"] = ids
    result["sourceFile"] = source_label
    extra = [column for column in df if column not in OUTPUT_COLUMNS]
    return result[[*OUTPUT_COLUMNS, *extra]], scenario_id


def run(
    data_dir,
    out_csv,
    lanes,
    r0=40.0,
    rmax=100.0,
    alpha=1.25,
    kcand=20,
    min_len=300,
    stride=1,
    strict_lane=True,
):
    import pandas as pd

    directory, output = Path(data_dir), Path(out_csv)
    files = sorted(path for path in directory.glob("*.csv") if path.is_file())
    if output.is_file():
        sources = [path for path in files if not path.samefile(output)]
        if len(sources) < len(files) and output.stat().st_size:
            header = pd.read_csv(output, nrows=0)
            if not {"scenarioId", "sourceFile"}.issubset(header.columns):
                raise ValueError("Choose an output path separate from the input CSV files.")
        files = sources
    if not files:
        raise FileNotFoundError(f"No input CSV files found in {directory}.")

    allowed_lanes = set(lanes)
    next_id = 1
    parts = []
    for path in files:
        try:
            frame = pd.read_csv(path)
        except (OSError, ValueError) as error:
            print(f"Skipping {path.name} ({error})", file=sys.stderr)
            continue
        missing = [name for name in REQUIRED_COLUMNS if name not in frame]
        if missing:
            print(f"Skipping {path.name} due to missing columns {missing}", file=sys.stderr)
            continue
        part, next_id = extract_scenarios_from_file(
            frame,
            path.stem,
            allowed_lanes,
            min_len=min_len,
            r0=r0,
            rmax=rmax,
            alpha=alpha,
            kcand=kcand,
            stride=stride,
            strict_lane=strict_lane,
            scenario_start_index=next_id,
        )
        if not part.empty:
            parts.append(part)

    if not parts:
        print("No matching scenarios found. No output was written.")
        return
    result = pd.concat(parts, ignore_index=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"Saved {next_id - 1} scenarios ({len(result)} rows) to {output}.")


def configure_parser(parser):
    parser.description = "Extract six-vehicle scenarios from CitySim CSV files."
    parser.epilog = (
        "Input files must contain frameNum, carId, carCenterX, carCenterY and laneId. "
        "The output CSV retains the original fields and adds scenarioId and sourceFile."
    )
    parser.add_argument(
        "--data-dir", "--data_dir", type=Path, required=True, help="Input CSV directory."
    )
    parser.add_argument(
        "--out-csv", "--out_csv", type=Path, required=True, help="Scenario CSV path."
    )
    parser.add_argument("--lanes", required=True, help="Comma-separated lane IDs.")
    parser.add_argument("--r0", type=float, default=40.0, help="Initial radius in pixels.")
    parser.add_argument("--rmax", type=float, default=100.0, help="Maximum radius in pixels.")
    parser.add_argument(
        "--alpha", type=float, default=1.25, help="Radius growth factor greater than one."
    )
    parser.add_argument(
        "--kcand", type=int, default=20, help="Number of nearest candidates to inspect."
    )
    parser.add_argument(
        "--min-len", "--min_len", type=int, default=300, help="Consecutive frames per vehicle."
    )
    parser.add_argument(
        "--stride", type=int, default=1, help="Step between eligible start frames."
    )
    parser.add_argument(
        "--relaxed-lane",
        "--relaxed_lane",
        action="store_true",
        help="Check lane IDs only at the first frame.",
    )


def run_from_args(args):
    run(
        data_dir=args.data_dir,
        out_csv=args.out_csv,
        lanes=[lane.strip() for lane in args.lanes.split(",") if lane.strip()],
        r0=args.r0,
        rmax=args.rmax,
        alpha=args.alpha,
        kcand=args.kcand,
        min_len=args.min_len,
        stride=args.stride,
        strict_lane=not args.relaxed_lane,
    )


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    configure_parser(parser)
    run_from_args(parser.parse_args())


if __name__ == "__main__":
    main()
