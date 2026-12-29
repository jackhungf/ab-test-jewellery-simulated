"""nb_helpers: the helper functions used by both notebooks.

ab_test_analysis.ipynb (full) and ab_test_highlights.ipynb (short) import this
module, so the two notebooks run the same code. The statistics themselves live
in abkit.py. This module only wires those formulas to the visitor-level
analysis table and formats the results.

Two functions stay in the notebooks on purpose: window_start() and
visitor_table(). They are the central data step (one row per exposed visitor)
and are kept visible so they can be read and explained in place.

No function here reads notebook globals. Settings arrive in a small frozen
dataclass, Settings, and pre-period inputs in Baseline. Handling options return
an ASSIGNMENT table (which visitors are analysed). The notebook then passes it
to visitor_table(), so the outcome roll-up is written only once.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

import abkit as ab

LOSS_OPTIONS = ("as_logged", "drop_window_all", "drop_window_browser", "restore_from_sessions")
GUARDRAIL_RULES = ("no_significant_harm", "non_inferiority")
SRM_COLS = ["n_control", "n_treatment", "observed_share_control", "chi2", "p_value", "srm_flag"]
METRIC_COLUMN = {"add_to_bag_rate": "added_to_bag", "conversion_rate": "converted"}


# --------------------------------------------------------------------------- settings
@dataclass(frozen=True)
class Settings:
    """Decided analysis settings, checked once when created.

    The last three fields are only needed by options that were not chosen
    (non-inferiority margins, restoring orphans by hash or by assumption).
    """
    primary_metric: str
    alpha: float
    power: float
    allocation: float
    mde_relative: float
    planned_weeks: int
    guardrail_rule: str
    dedup_orders: bool
    loss_treatment: str
    loss_browser: str
    loss_day_start: int
    loss_day_end: int
    srm_threshold: float
    guardrail_margins: dict | None = None
    orphan_arm_rule: str | None = None
    hash_salt: str | None = None

    def __post_init__(self):
        if self.primary_metric not in METRIC_COLUMN:
            raise ValueError(f"primary_metric must be one of {list(METRIC_COLUMN)}")
        if not (0 < self.alpha < 1 and 0 < self.power < 1 and 0 < self.allocation < 1):
            raise ValueError("alpha, power and allocation must lie strictly between 0 and 1")
        if not (self.mde_relative and self.mde_relative > 0 and self.planned_weeks and self.planned_weeks >= 1):
            raise ValueError("set a positive mde_relative and at least one planned week")
        if self.guardrail_rule not in GUARDRAIL_RULES:
            raise ValueError(f"guardrail_rule must be one of {GUARDRAIL_RULES}")
        if self.loss_treatment not in LOSS_OPTIONS:
            raise ValueError(f"loss_treatment must be one of {LOSS_OPTIONS}")
        if self.loss_day_end <= self.loss_day_start:
            raise ValueError("loss_day_end must be after loss_day_start")


@dataclass(frozen=True)
class Baseline:
    """Pre-period inputs to planning: metric baselines, revenue SD and weekly traffic."""
    rates: dict
    rpv_sd: float
    exposed_per_week: float
    orders_per_week: float


# --------------------------------------------------------------------------- planning
def n_per_arm(metric, mde, bl, cfg):
    """Visitors per arm to detect a relative lift `mde` in `metric` (means formula for revenue)."""
    if metric == "revenue_per_visitor":
        return ab.sample_size_two_means(bl.rates[metric], bl.rpv_sd, mde, alpha=cfg.alpha, power=cfg.power)["n_control"]
    return ab.sample_size_two_proportions(bl.rates[metric], mde, alpha=cfg.alpha, power=cfg.power)["n_control"]


def weeks_needed(n, bl, cfg):
    """Whole weeks of pre-period traffic needed to reach `n` visitors per arm."""
    return ab.test_duration_days(n, bl.exposed_per_week / 7, allocation=cfg.allocation)["weeks"]


def mde_for_weeks(metric, weeks, bl, cfg):
    """Smallest relative lift in `metric` detectable at cfg.power after `weeks` whole weeks."""
    n = weeks * bl.exposed_per_week * cfg.allocation
    if metric == "revenue_per_visitor":
        return ab.mde_two_means(bl.rates[metric], bl.rpv_sd, n, alpha=cfg.alpha, power=cfg.power)["mde_rel"]
    return ab.mde_for_sample_size(bl.rates[metric], n, alpha=cfg.alpha, power=cfg.power)["mde_rel"]


def conversion_harm_for_weeks(weeks, bl, cfg):
    """Smallest relative DECREASE in conversion detectable at cfg.power (solved numerically)."""
    n = weeks * bl.exposed_per_week * cfg.allocation
    gap = lambda r: ab.power_two_proportions(bl.rates["conversion_rate"], -r, n, alpha=cfg.alpha) - cfg.power
    return brentq(gap, 1e-8, 0.999)


def refund_harm_for_weeks(weeks, bl, cfg):
    """Smallest absolute increase in the per-order refund rate detectable at cfg.power."""
    n_orders = weeks * bl.orders_per_week * cfg.allocation
    return ab.mde_for_sample_size(bl.rates["refund_rate"], n_orders, alpha=cfg.alpha, power=cfg.power)["mde_abs"]


def guardrail_harm_table(weeks_list, bl, cfg):
    """Smallest harm each guardrail can detect, one row per test length in whole weeks."""
    return pd.DataFrame({
        "visitors_per_arm": [round(w * bl.exposed_per_week * cfg.allocation) for w in weeks_list],
        "conversion_rate (relative decrease)": [conversion_harm_for_weeks(w, bl, cfg) for w in weeks_list],
        "revenue_per_visitor (relative)": [mde_for_weeks("revenue_per_visitor", w, bl, cfg) for w in weeks_list],
        "orders_per_arm": [round(w * bl.orders_per_week * cfg.allocation) for w in weeks_list],
        "refund_rate (pp)": [100 * refund_harm_for_weeks(w, bl, cfg) for w in weeks_list],
    }, index=pd.Index(weeks_list, name="weeks"))


def style_guardrail_harm(table):
    """Format a guardrail_harm_table for display."""
    return table.style.format({"visitors_per_arm": "{:,}", "orders_per_arm": "{:,}",
                               "conversion_rate (relative decrease)": "{:.1%}",
                               "revenue_per_visitor (relative)": "{:.1%}", "refund_rate (pp)": "{:.1f}"})


# --------------------------------------------------------------------------- data checks
def coverage(name, df, ts):
    """Row count, first and last timestamp, and number of distinct days for one table."""
    return {"table": name, "rows": len(df), "first": df[ts].min(), "last": df[ts].max(),
            "days_with_rows": df[ts].dt.normalize().nunique()}


def balance(assign, col):
    """Arm shares of one pre-exposure feature and a chi-square test of independence."""
    tab = pd.crosstab(assign[col], assign.variant)
    chi2, p, dof, _ = stats.chi2_contingency(tab, correction=False)
    shares = (tab / tab.sum()).round(4)
    shares["diff_pp"] = 100 * (shares.treatment - shares.control)
    return shares, {"feature": col, "chi2": round(chi2, 2), "dof": dof, "p_value": p}


# --------------------------------------------------------------------------- loss handling
def in_loss_window(df, cfg):
    """True for visitors of cfg.loss_browser first exposed in the loss window (needs a `day` column)."""
    return (df.browser == cfg.loss_browser) & df.day.between(cfg.loss_day_start, cfg.loss_day_end - 1)


def as_logged(assign):
    """The assignment log as it is (the naive analysis)."""
    return assign


def drop_window_all(assign, cfg):
    """Drop every visitor first exposed in the loss window, all browsers, both arms."""
    return assign[~assign.day.between(cfg.loss_day_start, cfg.loss_day_end - 1)]


def drop_window_browser(assign, cfg):
    """Drop cfg.loss_browser visitors first exposed in the loss window, both arms."""
    return assign[~in_loss_window(assign, cfg)]


def hash_arm(visitor_id, salt, treatment_share=0.5):
    """Recompute an arm with a deterministic hash of salt and visitor ID."""
    digest = hashlib.blake2b(f"{salt}:{visitor_id}".encode(), digest_size=8).digest()
    return "treatment" if int.from_bytes(digest, "big") / 2**64 < treatment_share else "control"


def check_hash(assign, salt, treatment_share=0.5):
    """True only if the hash reproduces every logged arm."""
    agree = (assign.visitor_id.map(lambda v: hash_arm(v, salt, treatment_share)) == assign.variant).mean()
    print(f"hash reproduces {agree:.2%} of logged arms")
    return agree == 1.0


def restore_from_sessions(assign, sessions, start, rule, salt=None, treatment_share=0.5):
    """Add back orphan visitors with a product view; their arm comes from `rule` ("hash" or "assume_treatment")."""
    views = sessions[sessions.viewed_product & ~sessions.visitor_id.isin(assign.visitor_id)]
    first = views.sort_values("session_start_ts").groupby("visitor_id").first().reset_index()
    restored = first[["visitor_id", "device", "browser", "channel"]].copy()
    restored["first_exposure_ts"] = first.session_start_ts
    restored["visitor_type"] = np.nan
    if rule == "hash":
        if salt is None or not check_hash(assign, salt, treatment_share):
            raise ValueError("hash rule needs a salt that reproduces every logged arm")
        restored["variant"] = restored.visitor_id.map(lambda v: hash_arm(v, salt, treatment_share))
    elif rule == "assume_treatment":
        restored["variant"] = "treatment"
    else:
        raise ValueError("restore_from_sessions needs rule 'hash' or 'assume_treatment'")
    restored["day"] = (restored.first_exposure_ts - start).dt.days
    return pd.concat([assign[restored.columns.drop("day").tolist() + ["day"]], restored], ignore_index=True)


def handle_loss(option, assign, sessions, start, cfg):
    """Assignment rows to analyse under one handling option (feed the result to visitor_table)."""
    if option == "as_logged":
        return as_logged(assign)
    if option == "drop_window_all":
        return drop_window_all(assign, cfg)
    if option == "drop_window_browser":
        return drop_window_browser(assign, cfg)
    if option == "restore_from_sessions":
        return restore_from_sessions(assign, sessions, start, cfg.orphan_arm_rule, cfg.hash_salt, cfg.allocation)
    raise ValueError(f"unknown option {option!r}; choose from {LOSS_OPTIONS}")


# --------------------------------------------------------------------------- tests per arm
def split_arms(v):
    """Control rows and treatment rows of a visitor table."""
    return v[v.variant == "control"], v[v.variant == "treatment"]


def arm_summary(v):
    """Per-arm counts and every metric, formatted for reading; rates per exposed visitor, refund rate per order."""
    g = v.groupby("variant")
    out = pd.DataFrame({"visitors": g.size(), "added_to_bag": g.added_to_bag.sum(),
                        "converted": g.converted.sum(), "orders": g.orders.sum(),
                        "refunded_orders": g.refunded_orders.sum(), "revenue": g.revenue.sum()})
    out["add_to_bag_rate"] = out.added_to_bag / out.visitors
    out["conversion_rate"] = out.converted / out.visitors
    out["revenue_per_visitor"] = out.revenue / out.visitors
    out["aov"] = out.revenue / out.orders
    out["refund_rate"] = out.refunded_orders / out.orders
    shown = pd.DataFrame(index=out.index)
    for col in ["visitors", "added_to_bag", "converted", "orders", "refunded_orders"]:
        shown[col] = out[col].map("{:,}".format)
    shown["revenue"] = out.revenue.map("${:,.2f}".format)
    for col in ["add_to_bag_rate", "conversion_rate", "refund_rate"]:
        shown[col] = out[col].map("{:.2%}".format)
    shown["revenue_per_visitor"] = out.revenue_per_visitor.map("${:,.3f}".format)
    shown["aov"] = out.aov.map("${:,.2f}".format)
    return shown[out.columns].T


def prop_test(v, success_col, cfg):
    """Pooled two-proportion z-test of a 0/1 visitor column, treatment minus control."""
    c, t = split_arms(v)
    return ab.two_proportion_ztest(int(c[success_col].sum()), len(c), int(t[success_col].sum()), len(t),
                                   alpha=cfg.alpha)


def primary_test(v, cfg):
    """The z-test on the primary metric."""
    return prop_test(v, METRIC_COLUMN[cfg.primary_metric], cfg)


def refund_test(v, cfg):
    """z-test of refunded orders out of orders. If an arm has no orders, every estimate is NaN."""
    c, t = split_arms(v)
    o_c, o_t = int(c.orders.sum()), int(t.orders.sum())
    r_c, r_t = int(c.refunded_orders.sum()), int(t.refunded_orders.sum())
    if o_c == 0 or o_t == 0:
        keys = ["p_control", "p_treatment", "diff_abs", "diff_rel", "p_pool", "se_pooled", "z", "p_value",
                "se_unpooled", "ci_abs_low", "ci_abs_high", "ci_rel_low", "ci_rel_high"]
        return {k: float("nan") for k in keys}
    return ab.two_proportion_ztest(r_c, o_c, r_t, o_t, alpha=cfg.alpha)


def welch_revenue(v, cfg):
    """Welch t-test on revenue per exposed visitor (zeros included)."""
    c, t = split_arms(v)
    return ab.welch_ttest_means(c.revenue.to_numpy(), t.revenue.to_numpy(), alpha=cfg.alpha)


def bootstrap_revenue(v, cfg, n_boot, seed):
    """Seeded percentile bootstrap CI for the revenue-per-visitor difference."""
    c, t = split_arms(v)
    return ab.bootstrap_ci_diff_means(c.revenue.to_numpy(), t.revenue.to_numpy(), n_boot=n_boot,
                                      alpha=cfg.alpha, seed=seed)


def _guardrail_pass(d, lo, hi, control, higher_better, name, cfg):
    """Pass/fail for one guardrail under cfg.guardrail_rule. NaN CIs (not estimable) cannot show harm."""
    if cfg.guardrail_rule == "non_inferiority":
        if not cfg.guardrail_margins or cfg.guardrail_margins.get(name) is None:
            raise ValueError(f"non_inferiority needs a margin for {name}")
        margin = cfg.guardrail_margins[name] * (control if control is not None else 1)
        if np.isnan(lo) or np.isnan(hi):
            return margin, False
        return margin, ab.non_inferiority_check(d, lo, margin, higher_is_better=higher_better, ci_high=hi)["non_inferior"]
    if np.isnan(lo) or np.isnan(hi):
        return None, True
    return None, bool(hi >= 0) if higher_better else bool(lo <= 0)


def guardrail_decisions(v, cfg):
    """Pass/fail per guardrail and the largest harm its CI cannot rule out (the CI end on the harmful side)."""
    conv, refund, welch = prop_test(v, "converted", cfg), refund_test(v, cfg), welch_revenue(v, cfg)
    rows = [("conversion_rate", conv["diff_abs"], conv["ci_abs_low"], conv["ci_abs_high"], conv["p_control"], True),
            ("revenue_per_visitor", welch["diff"], welch["ci_low"], welch["ci_high"], welch["mean_control"], True),
            ("refund_rate", refund["diff_abs"], refund["ci_abs_low"], refund["ci_abs_high"], None, False)]
    out = []
    for name, d, lo, hi, control, higher_better in rows:
        margin, ok = _guardrail_pass(d, lo, hi, control, higher_better, name, cfg)
        harm = float("nan") if np.isnan(lo) or np.isnan(hi) else (max(0.0, -lo) if higher_better else max(0.0, hi))
        out.append({"guardrail": name, "diff": d, "ci_low": lo, "ci_high": hi, "margin_abs": margin,
                    "pass": ok, "largest_harm_not_ruled_out": harm,
                    "as_relative": harm / control if control else None})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- formatting
def fmt_p(p):
    """A p-value that cannot be read as zero: 2.4e-05 below 0.001, otherwise four decimals (0.5072)."""
    return f"{p:.1e}" if p < 0.001 else f"{p:.4f}"


def format_srm(srm):
    """An srm_test result as a readable Series."""
    return pd.Series({"n_control": f"{srm['n_control']:,}", "n_treatment": f"{srm['n_treatment']:,}",
                      "observed_share_control": f"{srm['observed_share_control']:.4f}",
                      "expected_share_control": f"{srm['expected_share_control']:.4f}",
                      "chi2": f"{srm['chi2']:.4f}", "p_value": fmt_p(srm["p_value"]), "srm_flag": srm["srm_flag"]})


def style_srm(table):
    """Format an SRM segment table (srm_by_segment rows) for display."""
    return table.style.hide(axis="index").format({"n_control": "{:,}", "n_treatment": "{:,}", "observed_share_control": "{:.4f}",
                                                  "chi2": "{:.4f}", "p_value": fmt_p})


def usd(x):
    """Signed dollar amount with three decimals, e.g. -$0.646."""
    return f"{'-' if x < 0 else '+'}${abs(x):.3f}"


def format_primary(prim):
    """The primary z-test as a readable Series (rates, differences, CIs, z, p)."""
    return pd.Series({"add_to_bag_control": f"{prim['p_control']:.2%}", "add_to_bag_treatment": f"{prim['p_treatment']:.2%}",
                      "absolute_diff (percentage points)": f"{100 * prim['diff_abs']:+.2f}",
                      "absolute_95ci (percentage points)": f"[{100 * prim['ci_abs_low']:+.2f}, {100 * prim['ci_abs_high']:+.2f}]",
                      "relative_lift": f"{prim['diff_rel']:+.1%}",
                      "relative_95ci": f"[{prim['ci_rel_low']:+.1%}, {prim['ci_rel_high']:+.1%}]",
                      "z": f"{prim['z']:.3f}", "p_value": f"{prim['p_value']:.3f}"})


def guardrail_summary(v, conv, welch, ref, guard, cfg):
    """One readable row per guardrail: both arms, difference, 95% CI, p, and the decision column.

    Under "no significant harm" the column is `significantly_worse` (the CI is entirely on the harmful side);
    under non-inferiority it is `non_inferiority_shown`. pp = percentage points.
    """
    c, t = split_arms(v)
    return pd.DataFrame({
        "control": [f"{conv['p_control']:.2%}", f"${welch['mean_control']:.3f}",
                    f"{int(c.refunded_orders.sum())}/{int(c.orders.sum())} = {ref['p_control']:.2%}"],
        "treatment": [f"{conv['p_treatment']:.2%}", f"${welch['mean_treatment']:.3f}",
                      f"{int(t.refunded_orders.sum())}/{int(t.orders.sum())} = {ref['p_treatment']:.2%}"],
        "difference": [f"{conv['diff_rel']:+.1%} rel", usd(welch['diff']), f"{100 * ref['diff_abs']:+.2f} pp"],
        "95% CI": [f"[{conv['ci_rel_low']:+.1%}, {conv['ci_rel_high']:+.1%}] rel",
                   f"[{usd(welch['ci_low'])}, {usd(welch['ci_high'])}]",
                   f"[{100 * ref['ci_abs_low']:+.2f}, {100 * ref['ci_abs_high']:+.2f}] pp"],
        "p_value": [f"{conv['p_value']:.3f}", f"{welch['p_value']:.3f}", f"{ref['p_value']:.3f}"],
        **({"significantly_worse": list(~guard["pass"])} if cfg.guardrail_rule == "no_significant_harm"
           else {"non_inferiority_shown": list(guard["pass"])}),
    }, index=["conversion_rate", "revenue_per_visitor", "refund_rate (follow-up)"])


# --------------------------------------------------------------------------- comparisons
def key_numbers(label, v, cfg, p_baseline):
    """One comparison row: n per arm, SRM p, power at the MDE, and every headline estimate."""
    atb, conv, ref, welch = primary_test(v, cfg), prop_test(v, "converted", cfg), refund_test(v, cfg), welch_revenue(v, cfg)
    n_c, n_t = int((v.variant == "control").sum()), int((v.variant == "treatment").sum())
    return {"analysis": label, "n_control": n_c, "n_treatment": n_t,
            "srm_p": ab.srm_test(n_c, n_t)["p_value"],
            "power_at_mde": ab.power_two_proportions(p_baseline, cfg.mde_relative, min(n_c, n_t), alpha=cfg.alpha),
            "atb_lift": atb["diff_rel"], "atb_ci_low": atb["ci_rel_low"], "atb_ci_high": atb["ci_rel_high"],
            "atb_p": atb["p_value"], "conv_lift": conv["diff_rel"], "conv_p": conv["p_value"],
            "rpv_diff": welch["diff"], "rpv_p": welch["p_value"], "refund_diff_pp": 100 * ref["diff_abs"]}


def loss_label(option, cfg, orphan_rule=None):
    """A plain-language label for a handling option, built from the settings (no hard-coded browser or week)."""
    lo, hi = cfg.loss_day_start, cfg.loss_day_end
    window = f"week {lo // 7 + 1}" if lo % 7 == 0 and hi - lo == 7 else f"days {lo} to {hi - 1}"
    rule = orphan_rule or cfg.orphan_arm_rule
    return {"as_logged": "as logged",
            "drop_window_all": f"all of {window} excluded",
            "drop_window_browser": f"{cfg.loss_browser} {window} excluded",
            "restore_from_sessions": ("missing visitors restored to treatment" if rule == "assume_treatment"
                                      else f"missing visitors restored by {rule}")}[option]


def comparison_table(tables, cfg, p_baseline, chosen):
    """key_numbers for each labelled visitor table; `chosen` flags rows whose label starts with it."""
    table = pd.DataFrame([key_numbers(label, v, cfg, p_baseline) for label, v in tables.items()]).set_index("analysis")
    table["chosen"] = [label.startswith(chosen) for label in table.index]
    return table


def style_comparison(table, cfg):
    """Format a comparison_table for display, with plain-language column headers (values unchanged)."""
    headers = {"n_control": "control n", "n_treatment": "treatment n", "srm_p": "SRM p",
               "power_at_mde": f"power at {cfg.mde_relative:.0%} MDE", "atb_lift": "add-to-bag lift",
               "atb_ci_low": "95% CI low", "atb_ci_high": "95% CI high", "atb_p": "add-to-bag p",
               "conv_lift": "conversion lift", "conv_p": "conversion p", "rpv_diff": "revenue per visitor diff",
               "rpv_p": "revenue p", "refund_diff_pp": "refund diff (pp)"}
    styled = table.style.format({"srm_p": fmt_p, "power_at_mde": "{:.1%}", "atb_lift": "{:+.1%}", "atb_ci_low": "{:+.1%}",
                               "atb_ci_high": "{:+.1%}", "atb_p": "{:.3f}", "conv_lift": "{:+.1%}", "conv_p": "{:.3f}",
                               "rpv_diff": usd, "rpv_p": "{:.3f}", "refund_diff_pp": "{:+.2f}",
                               "n_control": "{:,}", "n_treatment": "{:,}"})
    return styled.relabel_index([headers.get(c, c) for c in table.columns], axis="columns")


def by_segment(v, col, cfg):
    """Primary effect within each level of `col` (descriptive only); missing levels become "unknown"."""
    rows = []
    for level, part in v.assign(**{col: v[col].fillna("unknown")}).groupby(col):
        if part.variant.nunique() < 2:
            rows.append({col: level, "visitors": len(part), "note": "one arm only, no comparison"})
            continue
        r = primary_test(part, cfg)
        rows.append({col: level, "visitors": len(part), "atb_control": r["p_control"],
                     "atb_treatment": r["p_treatment"], "lift": r["diff_rel"],
                     "lift_ci_low": r["ci_rel_low"], "lift_ci_high": r["ci_rel_high"]})
    return pd.DataFrame(rows)


def style_segments(table):
    """Format a by_segment table for display."""
    return table.style.hide(axis="index").format({"atb_control": "{:.2%}", "atb_treatment": "{:.2%}", "lift": "{:+.1%}",
                                                  "lift_ci_low": "{:+.1%}", "lift_ci_high": "{:+.1%}",
                                                  "visitors": "{:,}"})
