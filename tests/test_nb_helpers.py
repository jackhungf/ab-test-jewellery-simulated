"""Tests for src/nb_helpers.py: settings checks, handling options, tests per arm and guardrail decisions.

Run from the project root:  python -m pytest -q tests/
"""
import math
import os
import sys
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import abkit as ab  # noqa: E402
import nb_helpers as nh  # noqa: E402

CFG = nh.Settings(primary_metric="add_to_bag_rate", alpha=0.05, power=0.80, allocation=0.5, mde_relative=0.10,
                  planned_weeks=4, guardrail_rule="no_significant_harm", dedup_orders=True,
                  loss_treatment="drop_window_browser", loss_browser="Safari", loss_day_start=0, loss_day_end=7,
                  srm_threshold=0.001)
BL = nh.Baseline(rates={"add_to_bag_rate": 0.14, "conversion_rate": 0.026, "revenue_per_visitor": 4.26,
                        "refund_rate": 0.095}, rpv_sd=30.8, exposed_per_week=6300.0, orders_per_week=165.0)


def visitors(n_c, n_t, atb=(0, 0), conv=(0, 0), revenue=(0.0, 0.0), refunded=(0, 0)):
    """A tiny visitor table: the first atb[i] / conv[i] visitors of arm i add to bag / buy."""
    rows = []
    for arm, n, a, c, rev, ref in [("control", n_c, atb[0], conv[0], revenue[0], refunded[0]),
                                   ("treatment", n_t, atb[1], conv[1], revenue[1], refunded[1])]:
        for i in range(n):
            rows.append({"variant": arm, "added_to_bag": i < a, "converted": i < c, "orders": int(i < c),
                         "refunded_orders": int(i < ref), "revenue": rev if i < c else 0.0,
                         "device": "mobile" if i % 2 else "desktop", "visitor_type": "new"})
    return pd.DataFrame(rows)


def assignments():
    return pd.DataFrame({"visitor_id": ["a", "b", "c", "d", "e", "f"],
                         "variant": ["control", "treatment", "control", "treatment", "control", "treatment"],
                         "browser": ["Safari", "Safari", "Chrome", "Safari", "Chrome", "Chrome"],
                         "device": "mobile", "channel": "direct", "visitor_type": "new",
                         "first_exposure_ts": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03",
                                                              "2026-01-09", "2026-01-10", "2026-01-11"]),
                         "day": [0, 1, 2, 8, 9, 10]})


# ---------------------------------------------------------------- settings
def test_settings_rejects_invalid_values():
    with pytest.raises(ValueError):
        replace(CFG, loss_treatment="TBD")
    with pytest.raises(ValueError):
        replace(CFG, guardrail_rule="vibes")
    with pytest.raises(ValueError):
        replace(CFG, alpha=1.5)
    with pytest.raises(ValueError):
        replace(CFG, mde_relative=None)


# ---------------------------------------------------------------- planning helpers agree with abkit
def test_planning_helpers_match_abkit():
    n = nh.n_per_arm("add_to_bag_rate", 0.10, BL, CFG)
    assert n == ab.sample_size_two_proportions(0.14, 0.10)["n_control"]
    assert nh.weeks_needed(n, BL, CFG) == math.ceil(n / (6300 * 0.5))
    # Round trip: at the required n, the detectable lift is the MDE again (up to the rounding of n).
    weeks = n / (6300 * 0.5)
    assert nh.mde_for_weeks("add_to_bag_rate", weeks, BL, CFG) == pytest.approx(0.10, rel=1e-3)
    # The conversion harm solved numerically gives exactly 80% power.
    r = nh.conversion_harm_for_weeks(4, BL, CFG)
    assert ab.power_two_proportions(0.026, -r, 4 * 6300 * 0.5) == pytest.approx(0.80, abs=1e-6)
    table = nh.guardrail_harm_table([2, 4], BL, CFG)
    assert list(table.index) == [2, 4] and table["refund_rate (pp)"].is_monotonic_decreasing


# ---------------------------------------------------------------- handling options
def test_handling_options_select_the_right_rows():
    a = assignments()
    assert list(nh.handle_loss("as_logged", a, None, None, CFG).visitor_id) == list("abcdef")
    assert list(nh.handle_loss("drop_window_all", a, None, None, CFG).visitor_id) == list("def")
    assert list(nh.handle_loss("drop_window_browser", a, None, None, CFG).visitor_id) == list("cdef")
    with pytest.raises(ValueError):
        nh.handle_loss("nonsense", a, None, None, CFG)


def test_restore_from_sessions_assume_treatment_and_hash_rules():
    a = assignments()
    s = pd.DataFrame({"visitor_id": ["x", "x", "y"], "viewed_product": [True, True, False],
                      "session_start_ts": pd.to_datetime(["2026-01-02 10:00", "2026-01-05 09:00", "2026-01-02 08:00"]),
                      "device": "mobile", "browser": "Safari", "channel": "direct"})
    start = pd.Timestamp("2026-01-01")
    out = nh.restore_from_sessions(a, s, start, rule="assume_treatment")
    x = out[out.visitor_id == "x"].iloc[0]
    assert len(out) == 7 and x.variant == "treatment" and x.day == 1 and pd.isna(x.visitor_type)
    with pytest.raises(ValueError):
        nh.restore_from_sessions(a, s, start, rule=None)          # no rule chosen
    with pytest.raises(ValueError):
        nh.restore_from_sessions(a, s, start, rule="hash")        # no salt
    with pytest.raises(ValueError):
        nh.handle_loss("restore_from_sessions", a, s, start, CFG)  # cfg.orphan_arm_rule is None


def test_hash_arm_is_deterministic_and_check_hash_needs_full_agreement():
    ids = [f"v{i}" for i in range(200)]
    arms = [nh.hash_arm(v, "salt") for v in ids]
    assert arms == [nh.hash_arm(v, "salt") for v in ids]
    assert 60 < arms.count("treatment") < 140
    a = pd.DataFrame({"visitor_id": ids, "variant": arms})
    assert nh.check_hash(a, "salt")
    assert not nh.check_hash(a, "other salt")


# ---------------------------------------------------------------- tests per arm
def test_prop_and_primary_test_match_abkit():
    v = visitors(100, 120, atb=(10, 20))
    assert nh.primary_test(v, CFG) == ab.two_proportion_ztest(10, 100, 20, 120)
    assert nh.prop_test(v, "added_to_bag", CFG)["p_value"] == ab.two_proportion_ztest(10, 100, 20, 120)["p_value"]


def test_refund_test_with_no_orders_in_an_arm_returns_nan():
    v = visitors(50, 50, conv=(0, 5), revenue=(0.0, 10.0))
    r = nh.refund_test(v, CFG)
    assert math.isnan(r["diff_abs"]) and math.isnan(r["p_value"])


def test_identical_all_zero_groups_pass_every_guardrail_without_warnings():
    # Both arms identical with no add-to-bags, no orders and zero revenue: nothing can show harm.
    v = visitors(40, 40)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g = nh.guardrail_decisions(v, CFG)
    assert g["pass"].all()
    rev = g.set_index("guardrail").loc["revenue_per_visitor"]
    assert rev["diff"] == 0 and rev["ci_low"] == 0 and rev["ci_high"] == 0


def test_identical_nonzero_groups_pass_every_guardrail():
    v = visitors(200, 200, atb=(30, 30), conv=(10, 10), revenue=(50.0, 50.0), refunded=(1, 1))
    g = nh.guardrail_decisions(v, CFG)
    assert g["pass"].all() and (g["diff"] == 0).all()


def test_clear_harm_blocks_the_guardrail():
    # Conversion 20% -> 5% on 400 visitors per arm is far outside chance.
    v = visitors(400, 400, conv=(80, 20), revenue=(50.0, 50.0))
    g = nh.guardrail_decisions(v, CFG).set_index("guardrail")
    assert not g.loc["conversion_rate", "pass"] and not g.loc["revenue_per_visitor", "pass"]
    assert g.loc["conversion_rate", "largest_harm_not_ruled_out"] > 0.10


def test_non_inferiority_needs_margins():
    v = visitors(100, 100, conv=(10, 10), revenue=(20.0, 20.0), refunded=(1, 1))
    with pytest.raises(ValueError):
        nh.guardrail_decisions(v, replace(CFG, guardrail_rule="non_inferiority"))
    margins = {"conversion_rate": 0.5, "revenue_per_visitor": 0.5, "refund_rate": 0.5}
    g = nh.guardrail_decisions(v, replace(CFG, guardrail_rule="non_inferiority", guardrail_margins=margins))
    assert "margin_abs" in g and g.margin_abs.notna().all()


# ---------------------------------------------------------------- comparisons and formatting
def test_comparison_table_flags_the_chosen_row():
    v1, v2 = visitors(100, 100, atb=(10, 15), conv=(2, 2), revenue=(5.0, 5.0), refunded=(1, 0)), visitors(90, 95, atb=(9, 9), conv=(2, 3), revenue=(5.0, 5.0))
    t = nh.comparison_table({"as logged": v1, "drop_window_browser": v2}, CFG, 0.14, chosen="drop_window_browser")
    assert list(t.chosen) == [False, True]
    assert t.loc["drop_window_browser", "n_control"] == 90
    assert t.loc["as logged", "atb_lift"] == pytest.approx(0.5)


def test_by_segment_notes_one_arm_levels():
    v = visitors(20, 20, atb=(4, 6))
    v.loc[v.index[:3], "visitor_type"] = None
    v.loc[v.index[:3], "variant"] = "control"
    out = nh.by_segment(v, "visitor_type", CFG)
    assert "one arm only" in out.set_index("visitor_type").loc["unknown", "note"]


def test_usd_and_format_primary():
    assert nh.usd(-0.6458) == "-$0.646" and nh.usd(0.17) == "+$0.170"
    s = nh.format_primary(ab.two_proportion_ztest(1582, 11191, 1633, 11092))
    assert s["relative_lift"] == "+4.1%" and s["p_value"] == "0.213"


# ---------------------------------------------------------------- display only (values unchanged)
def test_fmt_p_never_reads_as_zero():
    assert nh.fmt_p(2.390779519405954e-05) == "2.4e-05"
    assert nh.fmt_p(3.9e-34) == "3.9e-34"
    assert nh.fmt_p(0.50716) == "0.5072"
    assert nh.format_srm(ab.srm_test(12532, 11872))["p_value"] == "2.4e-05"


def test_loss_labels_come_from_the_settings():
    assert nh.loss_label("drop_window_browser", CFG) == "Safari week 1 excluded"
    assert nh.loss_label("drop_window_all", CFG) == "all of week 1 excluded"
    assert nh.loss_label("restore_from_sessions", CFG, "assume_treatment") == "missing visitors restored to treatment"
    assert nh.loss_label("drop_window_all", replace(CFG, loss_day_start=3, loss_day_end=6)) == "all of days 3 to 5 excluded"


def test_arm_summary_is_formatted():
    out = nh.arm_summary(visitors(1200, 1100, atb=(120, 99), conv=(30, 22), revenue=(150.0, 150.0), refunded=(3, 2)))
    assert out.loc["visitors", "control"] == "1,200"
    assert out.loc["add_to_bag_rate", "control"] == "10.00%"
    assert out.loc["revenue", "control"] == "$4,500.00" and out.loc["aov", "control"] == "$150.00"
    assert out.loc["revenue_per_visitor", "control"] == "$3.750"


def test_guardrail_summary_decision_column_follows_the_rule():
    v = visitors(400, 400, conv=(80, 20), revenue=(50.0, 50.0))
    args = nh.prop_test(v, "converted", CFG), nh.welch_revenue(v, CFG), nh.refund_test(v, CFG)
    out = nh.guardrail_summary(v, *args, nh.guardrail_decisions(v, CFG), CFG)
    assert out.loc["conversion_rate", "significantly_worse"] and "(Welch)" not in out.loc["revenue_per_visitor", "95% CI"]


def test_style_comparison_headers_and_dollars():
    v = visitors(100, 100, atb=(10, 15), conv=(2, 2), revenue=(5.0, 4.0), refunded=(1, 0))
    html = nh.style_comparison(nh.comparison_table({"as logged": v}, CFG, 0.14, chosen="as logged"), CFG).to_html()
    assert "power at 10% MDE" in html and "revenue per visitor diff" in html and "-$0.020" in html  # (8 - 10) / 100 visitors
