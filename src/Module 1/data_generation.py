from pathlib import Path

import numpy as np
import pandas as pd


def hours(path):
    tail = pd.DataFrame()
    for batch in pd.read_csv(path, chunksize=100_000):
        batch = pd.concat([tail, batch], ignore_index=True)
        assert batch.step.is_monotonic_increasing
        last = batch.step.iloc[-1]
        tail = batch.loc[batch.step == last].copy()
        yield from batch.loc[batch.step < last].groupby("step", sort=False)
    yield last, tail


def context(df, rng):
    web = rng.random(len(df)) < np.where(df.type.eq("TRANSFER"), 0.45, 0.25)
    device = rng.random(len(df)) < np.where(web, 0.18, 0.08)
    failed = rng.poisson(0.04 + 0.20 * device + 0.03 * web)
    mismatch = rng.random(len(df)) < (0.04 + 0.12 * device + 0.03 * web)
    return (
        np.where(web, "web", "mobile"),
        device.astype("int8"),
        failed.clip(0, 5).astype("int8"),
        mismatch.astype("int8"),
    )


def prepare(path, work):
    path = Path(path) / "PS_20174392719_1491204439457_log.csv"
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    output_csv = work / "full_dataset.csv"
    if output_csv.exists():
        output_csv.unlink()

    rng = np.random.default_rng(42)
    write_header = True
    for _, raw in hours(path):
        channel, new_device, failed_attempts, address_mismatch_flag = context(raw, rng)
        full_df = raw.assign(
            channel=channel,
            new_device=new_device,
            failed_attempts=failed_attempts,
            address_mismatch_flag=address_mismatch_flag,
        )
        full_df.to_csv(
            output_csv,
            mode="w" if write_header else "a",
            header=write_header,
            index=False,
        )
        write_header = False


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    prepare(project_root / "output" / "raw_data", project_root / "output" / "Data")
