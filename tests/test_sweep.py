"""Which leftover staging tables get removed. No Docker needed."""

import datetime as dt
import os
import random
import string
import sys
import uuid

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pipeline import schema, sweep

HOUR = 3600
OLD = 2 * HOUR
RUN = "6cbca8ff-7c1d-4a2e-9a35-0b7f4a1c2d3e"
LEFTOVER = schema.staging_table(dt.date(2026, 11, 27), RUN)  # ..._6cbca8ff7c1d


def _pick(tables, active=(), min_age=HOUR, only=None):
    return sweep.leftover_staging(tables, set(active), min_age, only=only)


# ---- the shared tag rule ----------------------------------------------------


def test_tag_is_the_one_staging_table_uses():
    assert schema.staging_tag(RUN) == "6cbca8ff7c1d"
    assert LEFTOVER == "market.option_quotes_staging_20261127_6cbca8ff7c1d"
    assert schema.staging_table(dt.date(2026, 1, 5), "ab-c") == (
        "market.option_quotes_staging_20260105_abc"
    )


def test_every_loader_name_matches_the_pattern():
    rng = random.Random(1)
    for _ in range(2000):
        day = dt.date(2026, 1, 1) + dt.timedelta(days=rng.randrange(3000))
        run_id = str(uuid.UUID(int=rng.getrandbits(128)))  # Dagster's run id form
        name = schema.staging_table(day, run_id)
        assert _pick([(name, OLD)]) == [name], name
        assert _pick([(name, OLD)], active={schema.staging_tag(run_id)}) == [], name


# ---- what is removed --------------------------------------------------------


def test_old_leftover_is_removed():
    assert _pick([(LEFTOVER, OLD)]) == [LEFTOVER]


def test_names_that_are_not_loader_staging_tables_are_never_removed():
    never = [
        "market.option_quotes",
        "market.option_quotes_staging_tcrossed_1a2b3c4d_ok",
        "market.option_quotes_staging_tnegative_1a2b3c4d_bad",
        "market.option_quotes_staging_20261127",
        "market.option_quotes_staging_20261127_",
        "market.option_quotes_staging_2026112_6cbca8ff7c1d",  # 7 digits
        "market.option_quotes_staging_202611270_6cbca8ff7c1d",  # 9 digits
        "market.option_quotes_staging_20261127_6cbca8ff7c1d0",  # 13-char tag
        "market.option_quotes_staging_20261127_6CBCA8FF7C1D",  # upper case
        "market.option_quotes_staging_20261127_6cbca8ff7c1d_ok",
        "market.option_quotes_staging_20261127_6cbca8-f7c1d",
        "market.option_quotes_staging_20261127_6cbca8ff7c1d\n",
        "market.option_quotes_staging_٢٠٢٦١١٢٧_6cbca8ff7c1d",  # non-ASCII digits
        "market.option_quotes_staging_20261127_6cbcä8ff7c1d",
        "xmarket.option_quotes_staging_20261127_6cbca8ff7c1d",
        "other.option_quotes_staging_20261127_6cbca8ff7c1d",
        "option_quotes_staging_20261127_6cbca8ff7c1d",  # no database
        "market.option_quotes_staging_20261127_6cbca8ff7c1d.x",
        "market.xoption_quotes_staging_20261127_6cbca8ff7c1d",
        "market.option_quotesXstaging_20261127_6cbca8ff7c1d",
    ]
    assert _pick([(n, 10 * OLD) for n in never], min_age=0) == []


def test_shortest_and_longest_tags_match():
    names = [
        "market.option_quotes_staging_20251231_a",
        "market.option_quotes_staging_20251231_0123456789ab",
    ]
    assert _pick([(n, OLD) for n in names]) == names


def test_age_boundary_is_the_minimum_age():
    assert _pick([(LEFTOVER, HOUR)]) == [LEFTOVER]
    assert _pick([(LEFTOVER, HOUR - 1)]) == []
    assert _pick([(LEFTOVER, 0)], min_age=0) == [LEFTOVER]
    assert _pick([(LEFTOVER, -5)], min_age=0) == []  # clock skew: newer than now
    assert sweep.MIN_AGE_SECONDS == HOUR


def test_a_table_of_an_active_run_is_kept_however_old():
    other = schema.staging_table(dt.date(2026, 11, 26), "1d9109b0-2f3e-4b5a")
    tables = [(LEFTOVER, 100 * OLD), (other, 100 * OLD)]
    assert _pick(tables, active={schema.staging_tag(RUN)}) == [other]


def test_the_current_runs_own_table_is_kept():
    # The asset adds its own run's tag to the active set; with it there, the
    # table survives even when it is old enough.
    own = sweep.excluded_tags(active_run_ids=[], own_run_id=RUN)
    assert own == {"6cbca8ff7c1d"}
    assert _pick([(LEFTOVER, 100 * OLD)], active=own) == []


def test_only_restricts_to_the_given_names():
    other = schema.staging_table(dt.date(2025, 12, 31), "zz")
    tables = [(LEFTOVER, OLD), (other, OLD)]
    assert _pick(tables, only={other}) == [other]
    assert _pick(tables, only=set()) == []
    # `only` widens nothing: a non-loader name stays even when listed
    ok = "market.option_quotes_staging_tcrossed_1a2b3c4d_ok"
    assert _pick([(ok, OLD)], only={ok}) == []


# ---- property: random names, ages and active sets ---------------------------
# (Hypothesis is not a dependency here; a seeded loop stands in for it.)


def _looks_like_loader_name(full):
    """Written without a regex, so it does not share the code's mistakes."""
    db, dot, rest = full.partition(".")
    prefix = "option_quotes_staging_"
    if db != "market" or not dot or not rest.startswith(prefix):
        return None
    parts = rest[len(prefix) :].split("_")
    if len(parts) != 2:
        return None
    day, tag = parts
    ascii_digits, lower_alnum = (
        set(string.digits),
        set(string.ascii_lowercase + string.digits),
    )
    if len(day) != 8 or not set(day) <= ascii_digits:
        return None
    if not 1 <= len(tag) <= 12 or not set(tag) <= lower_alnum:
        return None
    return tag


def _random_name(rng):
    alphabet = string.ascii_lowercase + string.digits
    tag = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 12)))
    name = f"market.option_quotes_staging_{rng.randrange(10**8):08d}_{tag}"
    for _ in range(rng.choice([0, 0, 1, 2])):  # mutate some of them
        i = rng.randrange(len(name) + 1)
        op = rng.randrange(3)
        ch = rng.choice(alphabet + "_.-AZ\n é٣")
        if op == 0:
            name = name[:i] + ch + name[i:]
        elif op == 1 and i < len(name):
            name = name[:i] + name[i + 1 :]
        elif i < len(name):
            name = name[:i] + ch + name[i + 1 :]
    return name


def test_property_removed_means_loader_name_old_enough_and_not_active():
    rng = random.Random(20261129)
    for _ in range(3000):
        tables = [(_random_name(rng), rng.randint(-10, 3 * HOUR)) for _ in range(8)]
        active = {
            t
            for n, _ in tables
            if (t := _looks_like_loader_name(n)) and rng.random() < 0.3
        }
        min_age = rng.choice([0, 1, HOUR, 2 * HOUR])
        got = _pick(tables, active=active, min_age=min_age)
        expected = [
            n
            for n, age in tables
            if (t := _looks_like_loader_name(n)) and t not in active and age >= min_age
        ]
        assert got == expected, (tables, active, min_age)


# ---- the sweep against a fake client ----------------------------------------


class Log:
    def __init__(self):
        self.info_lines, self.warnings = [], []

    def info(self, m):
        self.info_lines.append(m)

    def warning(self, m):
        self.warnings.append(m)


class FakeClient:
    def __init__(self, rows, fail_drop=(), fail_query=False):
        self.rows, self.fail_drop, self.fail_query = rows, set(fail_drop), fail_query
        self.commands, self.queries = [], []

    def query(self, sql, parameters=None):
        self.queries.append((sql, parameters))
        if self.fail_query:
            raise RuntimeError("system.tables unavailable")
        return type("R", (), {"result_rows": self.rows})()

    def command(self, sql):
        self.commands.append(sql)
        if any(n in sql for n in self.fail_drop):
            raise RuntimeError("drop refused")


def test_sweep_drops_with_drop_staging_and_logs_the_count_and_names():
    keep = "market.option_quotes_staging_tcrossed_1a2b3c4d_ok"
    client = FakeClient([(LEFTOVER.split(".", 1)[1], OLD), (keep.split(".")[1], OLD)])
    log = Log()
    dropped = sweep.sweep_staging(client, set(), log)
    assert dropped == [LEFTOVER]
    assert client.commands == [schema.drop_staging(LEFTOVER)]
    assert log.info_lines == [f"Removed 1 leftover staging table: {LEFTOVER}"]
    assert log.warnings == []
    # the age is worked out by ClickHouse, against its own clock
    sql, params = client.queries[0]
    assert "now()" in sql and "metadata_modification_time" in sql
    assert params == {"db": "market"}


def test_sweep_with_nothing_to_remove_says_zero():
    log = Log()
    assert sweep.sweep_staging(FakeClient([]), set(), log) == []
    assert log.info_lines == ["Removed 0 leftover staging tables"]


def test_one_failed_drop_is_logged_and_the_rest_still_go():
    a = schema.staging_table(dt.date(2026, 11, 2), "aaa")
    b = schema.staging_table(dt.date(2026, 11, 3), "bbb")
    c = schema.staging_table(dt.date(2026, 11, 4), "ccc")
    rows = [(n.split(".", 1)[1], OLD) for n in (a, b, c)]
    client, log = FakeClient(rows, fail_drop=[b]), Log()
    assert sweep.sweep_staging(client, set(), log) == [a, c]
    assert len(client.commands) == 3
    assert log.info_lines == [f"Removed 2 leftover staging tables: {a}, {c}"]
    assert len(log.warnings) == 1 and b in log.warnings[0]


def test_a_failed_query_only_warns():
    client, log = FakeClient([], fail_query=True), Log()
    assert sweep.sweep_staging(client, set(), log) == []
    assert client.commands == []
    assert len(log.warnings) == 1 and "leftover staging" in log.warnings[0]
