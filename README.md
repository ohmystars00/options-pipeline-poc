# Options market-data pipeline: proof of concept

[![CI](https://github.com/ohmystars00/options-pipeline-poc/actions/workflows/ci.yml/badge.svg)](https://github.com/ohmystars00/options-pipeline-poc/actions/workflows/ci.yml)

A daily pipeline for US equity options quotes, built on **ClickHouse** and **Dagster**. It loads one
trading day at a time, checks the day before anyone can see it, and moves older days to cheaper
storage automatically. It runs on a single machine with Docker Compose.

The data is **synthetic**: realistic in shape, generated rather than licensed, and every row is
marked as synthetic. The point is the pipeline design, which is meant to carry over to real feeds
and to much larger archives.

## What it does

- **One partition per trading day.** Dagster lists every NYSE trading day from 2026-01-02 as a
  partition: weekends and market holidays are left out, with the holidays worked out from the
  exchange's rules (`pipeline/market_calendar.py`). Running one, or backfilling a range, loads
  those days.
- **Runs by itself.** A schedule loads each trading day at 00:05 New York time, once the day is
  over. Passing errors (a dropped connection) are retried twice; a day that fails its checks is
  never retried.
- **Failures are reported.** A sensor writes every failed load to `market.pipeline_alerts`, naming
  the checks that failed, and posts it to a chat webhook if `ALERT_WEBHOOK_URL` is set.
- **About 4.5 million quotes per day:** 20 underlyings (index ETFs and large-cap stocks), one
  snapshot a minute from 09:30 to 16:00 New York time, 41 strikes, calls and puts, and up to 8
  expiries (the next 4 weekly and next 4 monthly).
- **Checked before it is published.** Each day loads into its own staging table first, and these
  14 checks run on staging:
  - at least 1,000,000 quotes
  - every bid at most its ask
  - no negative bid or ask
  - every price a finite number
  - no quote outside the no-arbitrage price bounds
  - calls and puts of the same strike agree with put-call parity
  - calls get cheaper and puts dearer as the strike rises
  - between neighbouring strikes, no price moves by more than the discounted strike gap (the
    call-spread slope)
  - prices are convex across strikes
  - every underlying present
  - every row dated the day being loaded, and the day not empty
  - no quote staged twice
  - every underlying complete: every snapshot, expiry and contract present
  - at least 80% of the average size of the last 5 loaded days

  Only if all 14 pass does the day replace the live one in a single step (ClickHouse
  `REPLACE PARTITION`). A failed day fails the run, records which check failed, and leaves the live
  table untouched.
- **Reloads are safe.** Reloading a day replaces it whole, so the count never doubles. Two runs of
  the same day at once each use their own staging table, and the last one to finish wins with a
  complete day.
- **Cleans up after crashes.** A run that was killed mid-load can leave a staging table behind.
  Each new run removes those, but never one that belongs to a run still in progress.
- **Hot and cold storage.** New days land on fast storage (SSD). A ClickHouse TTL moves days older
  than a week to a second disk you choose (`COLD_DIR`), and queries see both transparently.
- **Checks its own claims.** Seven read-only checks test what this README promises about the
  stored data:
  - every loaded day has at least 1,000,000 quotes, all synthetic
  - every loaded day is a trading day
  - no quote is stored twice
  - days older than a week are on the cold disk, and newer days on the SSD
  - every stored day still passes the 14 load checks
  - the latest trading day is loaded
  - the nightly load and the failed-load alert are switched on

  The `verify_claims` job runs them every day at 06:00 New York time. Results appear on the Checks
  tab of the `stored_option_quotes` asset in Dagster. The checks never write, launch runs or change
  a schedule.

### How the synthetic quotes are made

The generator aims for data that behaves like a real options market, so the tests that look for
market structure have something real to check:

- Underlying prices follow a random walk from day to day, and within the day a path pinned to that
  day's close.
- Each underlying has its own SVI volatility smile and dividend yield. Index ETFs carry the most
  put skew (about 7-8 vol points at 30 days), large single stocks 3-4, and the most volatile names
  1-2 with a call wing. At-the-money vol equals the day's level at every expiry.
- Tests check the surface is free of static arbitrage: no butterfly arbitrage (Gatheral-Jacquier),
  no calendar arbitrage, and positive variance throughout.
- Prices are Black-Scholes-Merton with the name's dividend yield, and bid/ask sit on the Penny
  Interval Program tick grid: SPY, QQQ and IWM quote in $0.01 at every price; every other name in
  $0.01 below $3.00 and $0.05 at $3.00 or higher. Far out-of-the-money strikes get wider spreads.
- Every random draw is seeded from the date, so reloading a day reproduces it exactly.

## Quick start

You need Docker with Compose.

```sh
cp .env.example .env              # set both passwords; optionally set COLD_DIR
docker compose up -d --build
```

Then:

- **Dagster** at <http://localhost:3300>: open the `option_quotes` asset, pick some days and
  materialize them, or launch a backfill. The daemon starts the runs and keeps both schedules
  going.
- **ClickHouse** at <http://localhost:8123/play> (user and password from `.env`). For example:

```sql
-- Rows per loaded day
SELECT trade_date, count() FROM market.option_quotes GROUP BY trade_date ORDER BY trade_date;

-- Where each day is stored (hot = SSD, cold = the COLD_DIR disk)
SELECT partition, disk_name, sum(rows) FROM system.parts
WHERE table = 'option_quotes' AND active GROUP BY partition, disk_name ORDER BY partition;
```

Both pages listen on localhost only. Dagster runs as three containers: the webserver (the page),
the daemon (schedules, the alert sensor, the run queue; every run executes here), and Postgres,
which keeps the run, schedule and event history and publishes no port. `docker-compose.yml` caps
memory at 8 GB for ClickHouse, 4 GB for the webserver, 6 GB for the daemon and 1 GB for Postgres.

To check the claims from the command line:

```sh
docker compose exec dagster python -m pipeline.verify
```

It prints one PASS or FAIL line per claim and exits non-zero if any claim fails. Run on the host
instead (`python -m pipeline.verify`, after the test setup below), it reads ClickHouse on
localhost with the login from `.env`; the last claim, about the schedule and the alert, needs
Dagster's records and is skipped there.

## What a run looks like

`docker compose exec -T dagster python -m pipeline.verify` on a stack with 13 loaded days. A fresh
stack shows its own numbers. In the output, "hard drive" means the cold storage and "SSD" the hot
storage.

```text
PASS  Every loaded day has at least 1,000,000 quotes, all synthetic  — 13 days. The smallest has 4,488,680 quotes, all synthetic
PASS  Every loaded day is a day the stock market was open  — 13 days, all trading days
PASS  No quote is stored twice  — 13 days, 58,352,840 quotes, each stored once
PASS  Days older than a week are on the hard drive, newer days on the SSD  — 8 days on the hard drive, 5 on the SSD
PASS  Every stored day passes the checks a day must pass to be loaded  — 13 days pass all 14 load checks
PASS  The latest trading day is loaded  — 2026-12-04 is loaded
PASS  The nightly load and the failed-load alert are switched on  — Both are switched on
```

## Tests

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
ruff check . && ruff format --check .
pytest
```

The unit and market-shape tests run anywhere. The live tests need the stack up and a filled-in
`.env`; without them each one is reported as skipped ("needs the running stack"), never as
passed. A few tests read the stack's resolved configuration and need only the `docker` CLI. CI
runs the lint, the format check and the tests on every push and pull request to `main`, with no
stack, so there the live tests are skipped.

The tests come in three groups:

- **Unit tests** need nothing running: the generator, the market calendar, the SQL, the publish
  checks (each one against deliberately planted bad quotes), the claims checks, the schedule, the
  alerts, and the cleanup rules.
- **Market-shape tests** check that the data looks like an options market, working volatility back
  out of the quoted prices rather than trusting the stored column: puts priced above calls
  (skew), and spreads wider, as a share of price, far from the money. Deliberately broken data (a
  flat smile, a mirrored smile, constant spreads) must fail them, which proves the tests can catch
  bad data.
- **Live tests** run against the stack: the publish path against real ClickHouse, failure handling
  inside the Dagster container, and the acceptance tests in `tests/acceptance/`. The tests that
  run inside the container first check that it is running the same code as the working tree, and
  fail if not. If you change `pipeline/`, rebuild with `docker compose up -d --build dagster dagster-daemon`.

The acceptance tests were written before the pipeline, as plain-language statements of what "done"
means, e.g. *"When I reload a day, the count stays the same (no duplicates)."* They were then frozen
for the build.

## Known gaps

- Unscheduled closures (such as a national day of mourning) are not predicted; add them to
  `UNSCHEDULED_CLOSURES` in `pipeline/market_calendar.py`. Early-close days still quote to 16:00.
- Dagster has no login of its own: keep its port on localhost, as `docker-compose.yml` does.
- An alert's error text is shortened, not scrubbed, before it is posted to the webhook.
- The exact one-week boundary (a day that is exactly 7 days old stays hot) is checked by
  arithmetic, not by watching a day move on that date.
- The crash cleanup treats a staging table older than an hour as abandoned when it cannot see the
  run that owns it. A single load running longer than an hour on another Dagster instance would
  lose its staging table.
- One failure test uses a date inside the normal range, so a backfill of that same day during the
  test can make it fail falsely. It cannot publish anything.

## Not in this version

- Real market data (OPRA or a vendor feed). These carry licences. A real source would take the
  generator's place; the staging, checks and storage stay the same.
- Live streaming: a Redpanda (Kafka) feed is the planned next milestone.
- Data-quality dashboards and a volatility-surface view.
- A comparison of the synthetic surface against real market data.
- Kubernetes, multiple machines, or cloud object storage.

## Layout

| Path | Contents |
|---|---|
| `pipeline/` | Dagster definitions, the quote generator, the ClickHouse schema, the publish step, the claims checks (`verify.py`), staging cleanup |
| `tests/` | Unit, market-shape and live tests; `tests/acceptance/` holds the acceptance tests |
| `docker/` | ClickHouse storage and server settings, the Dagster image and instance settings |
| `docker-compose.yml` | The stack: ClickHouse, the Dagster webserver and daemon, Postgres, and a one-time step that sets disk permissions |
| `.github/workflows/ci.yml` | Lint, format check and tests on every push and pull request |
