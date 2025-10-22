import pandas as pd
import numpy as np
from pathlib import Path
from math import sqrt
import datetime
import json
import plotly.express as px
import plotly.graph_objects as go

# ---------- CONFIG ----------
INPUT_CSV = "classified_transcripts.csv"
OUTPUT_DIR = Path("samples_out")
CHART_DIR = OUTPUT_DIR / "charts"
LOG_FILE = OUTPUT_DIR / "history_log.csv"
DRIFT_FILE = OUTPUT_DIR / "drift_report.json"
DASHBOARD_FILE = OUTPUT_DIR / "dashboard.html"

REVIEW_SIZES = [100, 500, 1000, 3000]
SEED = 42
np.random.seed(SEED)

# Allocation ratios (A/B/C/D)
ALLOC = {"A_pos": 0.50, "B_neg_near": 0.30, "C_neg_high": 0.10, "D_special": 0.10}

# Confidence thresholds
LOW_TH, MID_TH = 0.05, 0.20

# Drift/alert thresholds (relative drops vs previous run)
ALERT_THRESHOLDS = {
    "precision_drop": 0.05,  # 5% absolute drop
    "recall_drop": 0.05,     # 5% absolute drop
    "f1_drop": 0.05          # 5% absolute drop
}
MIN_BASE_N = 200  # only evaluate drift if previous run had at least this many labeled records

# ---------- SAMPLING ----------
def define_buckets(df):
    diff = np.abs(df["score"] - 0.5)
    df["conf_bucket"] = np.select(
        [diff <= LOW_TH, diff <= MID_TH, diff > MID_TH],
        ["low", "mid", "high"]
    )

    conditions = [
        (df["predicted_label"] == "pos"),
        (df["predicted_label"] == "neg") & (df["conf_bucket"].isin(["low", "mid"])),
        (df["predicted_label"] == "neg") & (df["conf_bucket"] == "high")
    ]
    df["pool"] = np.select(conditions, ["A_pos", "B_neg_near", "C_neg_high"], default="unknown")

    combo_counts = df.groupby(["product", "channel"]).size()
    rare_combos = combo_counts[combo_counts < 0.01 * len(df)].index
    df["is_rare"] = df[["product", "channel"]].apply(tuple, axis=1).isin(rare_combos)

    len_p5, len_p95 = np.percentile(df["length"].dropna(), [5, 95]) if "length" in df else (0, np.inf)
    df["is_ood"] = False
    if "length" in df:
        df.loc[(df["length"] < len_p5) | (df["length"] > len_p95), "is_ood"] = True

    df["risk_weight"] = df.get("risk_weight", 1)
    df["is_special"] = (df["is_rare"]) | (df["is_ood"]) | (df["risk_weight"] > 1)
    return df

def stratified_sample(df, n_target):
    samples = []
    for pool_name, frac in ALLOC.items():
        n_pool = int(n_target * frac)
        pool_df = df[df["pool"] == pool_name] if pool_name != "D_special" else df[df["is_special"]]
        if pool_df.empty:
            continue

        strata = pool_df.groupby(["product", "channel"], group_keys=False)
        counts = strata.size()
        weights = counts / counts.sum()
        n_stratum = (weights * n_pool).round().astype(int).clip(lower=1)
        for (prod, chan), n_s in n_stratum.items():
            subset = pool_df[(pool_df["product"] == prod) & (pool_df["channel"] == chan)]
            if subset.empty:
                continue
            n_s = min(n_s, len(subset))
            samples.append(subset.sample(n=n_s, random_state=SEED))
    return pd.concat(samples).drop_duplicates(subset="id")

def save_samples(df):
    OUTPUT_DIR.mkdir(exist_ok=True)
    for n in REVIEW_SIZES:
        sample_df = stratified_sample(df, n)
        out_path = OUTPUT_DIR / f"sample_{n}.csv"
        sample_df.to_csv(out_path, index=False)
        print(f"✅ Saved {len(sample_df)} rows → {out_path}")

# ---------- EVALUATION ----------
def wilson_ci(successes, n):
    if n == 0: return (0, 0)
    z = 1.96
    phat = successes / n
    denom = 1 + z**2 / n
    center = phat + z**2 / (2*n)
    margin = z * sqrt((phat*(1-phat)/n) + (z**2/(4*n**2)))
    lower = (center - margin) / denom
    upper = (center + margin) / denom
    return (max(0, lower), min(1, upper))

def evaluate_predictions(pred_df, human_df):
    df = pred_df.merge(human_df, on="id", how="inner", suffixes=("_pred", "_human"))
    df["tp"] = (df["predicted_label"] == "pos") & (df["human_label"] == "pos")
    df["fp"] = (df["predicted_label"] == "pos") & (df["human_label"] == "neg")
    df["fn"] = (df["predicted_label"] == "neg") & (df["human_label"] == "pos")

    def summarize(group):
        tp, fp, fn = group["tp"].sum(), group["fp"].sum(), group["fn"].sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        prec_ci = wilson_ci(tp, tp + fp)
        rec_ci = wilson_ci(tp, tp + fn)
        return pd.Series({
            "n": len(group),
            "tp": tp, "fp": fp, "fn": fn,
            "precision": precision,
            "precision_CI_lower": prec_ci[0],
            "precision_CI_upper": prec_ci[1],
            "recall": recall,
            "recall_CI_lower": rec_ci[0],
            "recall_CI_upper": rec_ci[1],
            "f1": f1
        })

    overall = summarize(df)
    grouped = df.groupby(["product", "channel"]).apply(summarize).reset_index()

    OUTPUT_DIR.mkdir(exist_ok=True)
    grouped.to_csv(OUTPUT_DIR / "evaluation_by_product_channel.csv", index=False)
    overall.to_frame().T.to_csv(OUTPUT_DIR / "evaluation_overall.csv", index=False)
    print("✅ Evaluation results saved")
    return grouped, overall

# ---------- LOGGING & DRIFT ----------
def log_run(overall):
    timestamp = datetime.datetime.now().isoformat(timespec="seconds")
    row = overall.copy()
    row["timestamp"] = timestamp
    row_df = row.to_frame().T
    if LOG_FILE.exists():
        history = pd.read_csv(LOG_FILE)
        history = pd.concat([history, row_df], ignore_index=True)
    else:
        history = row_df
    history.to_csv(LOG_FILE, index=False)
    print(f"🕒 Logged run at {timestamp}")
    return timestamp

def check_drift():
    """Compare the latest run to the previous run; write DRIFT_FILE and return dict."""
    if not LOG_FILE.exists():
        report = {"status": "no_history", "message": "No history_log.csv yet."}
        DRIFT_FILE.write_text(json.dumps(report, indent=2))
        return report

    hist = pd.read_csv(LOG_FILE)
    if len(hist) < 2:
        report = {"status": "insufficient_history", "message": "Need at least two runs to assess drift."}
        DRIFT_FILE.write_text(json.dumps(report, indent=2))
        return report

    last = hist.iloc[-1].to_dict()
    prev = hist.iloc[-2].to_dict()

    # Guard on n
    if ("n" not in prev) or (pd.isna(prev["n"])) or (int(prev["n"]) < MIN_BASE_N):
        report = {"status": "low_base_n", "message": f"Previous run n<{MIN_BASE_N}; drift skipped."}
        DRIFT_FILE.write_text(json.dumps(report, indent=2))
        return report

    deltas = {
        "precision_delta": float(last.get("precision", 0)) - float(prev.get("precision", 0)),
        "recall_delta":    float(last.get("recall", 0))    - float(prev.get("recall", 0)),
        "f1_delta":        float(last.get("f1", 0))        - float(prev.get("f1", 0)),
    }

    alerts = []
    if deltas["precision_delta"] < -ALERT_THRESHOLDS["precision_drop"]:
        alerts.append(f"Precision dropped {abs(deltas['precision_delta']):.3f} (> {ALERT_THRESHOLDS['precision_drop']:.3f})")
    if deltas["recall_delta"] < -ALERT_THRESHOLDS["recall_drop"]:
        alerts.append(f"Recall dropped {abs(deltas['recall_delta']):.3f} (> {ALERT_THRESHOLDS['recall_drop']:.3f})")
    if deltas["f1_delta"] < -ALERT_THRESHOLDS["f1_drop"]:
        alerts.append(f"F1 dropped {abs(deltas['f1_delta']):.3f} (> {ALERT_THRESHOLDS['f1_drop']:.3f})")

    status = "drift_alert" if alerts else "no_drift"
    report = {
        "status": status,
        "timestamp_latest": last.get("timestamp"),
        "timestamp_previous": prev.get("timestamp"),
        "latest": {k: last.get(k) for k in ["n","precision","recall","f1"]},
        "previous": {k: prev.get(k) for k in ["n","precision","recall","f1"]},
        "deltas": deltas,
        "alerts": alerts
    }
    DRIFT_FILE.write_text(json.dumps(report, indent=2))
    print(("⚠️ Drift detected: " + "; ".join(alerts)) if alerts else "✅ No drift detected.")
    return report

# ---------- DASHBOARD ----------
def build_dashboard(grouped, overall, drift_report):
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    # Bar chart (precision/recall/f1 by product)
    prod = grouped.groupby("product")[["precision", "recall", "f1"]].mean().reset_index()
    fig1 = px.bar(prod, x="product", y=["precision", "recall", "f1"],
                  barmode="group", title="Precision / Recall / F1 by Product (avg)")
    fig1.update_layout(yaxis=dict(range=[0, 1]))

    # Heatmap of precision by product×channel
    fig2 = px.imshow(
        grouped.pivot(index="product", columns="channel", values="precision"),
        color_continuous_scale="Blues",
        title="Precision Heatmap by Product × Channel",
        zmin=0, zmax=1
    )

    # Trend over time (from history)
    if LOG_FILE.exists():
        hist = pd.read_csv(LOG_FILE)
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=hist["timestamp"], y=hist["precision"], mode="lines+markers", name="Precision"))
        fig3.add_trace(go.Scatter(x=hist["timestamp"], y=hist["recall"], mode="lines+markers", name="Recall"))
        fig3.add_trace(go.Scatter(x=hist["timestamp"], y=hist["f1"], mode="lines+markers", name="F1"))
        fig3.update_layout(title="Metric Trends Over Time", yaxis=dict(range=[0, 1]))
    else:
        fig3 = go.Figure().update_layout(title="No history data yet")

    # Drift banner
    banner = "<div style='padding:10px;border-radius:8px;margin:10px 0;{}'><b>{}</b>{}</div>"
    if drift_report["status"] == "drift_alert":
        color = "background:#fff3cd;border:1px solid #ffeeba;color:#856404"
        msg = "Drift alert!"
        details = "<br/>" + "<br/>".join(drift_report["alerts"])
    elif drift_report["status"] in ("no_drift",):
        color = "background:#e8f5e9;border:1px solid #c8e6c9;color:#256029"
        msg = "No drift detected."
        details = ""
    else:
        color = "background:#e3f2fd;border:1px solid #bbdefb;color:#0d47a1"
        msg = "Drift not evaluated."
        details = f"<br/>{drift_report.get('message','')}"

    with open(DASHBOARD_FILE, "w") as f:
        f.write("<h1>LLM Classification QA Dashboard</h1>")
        f.write("<h3>Run Date: " + datetime.datetime.now().isoformat(timespec='seconds') + "</h3>")
        f.write(banner.format(color, msg, details))
        f.write("<h3>Overall</h3>")
        # ✅ fixed line below
        f.write(overall.to_frame().T.to_html(index=False, float_format=lambda x: f"{x:.3f}"))

        f.write(fig1.to_html(full_html=False, include_plotlyjs="cdn"))
        f.write(fig2.to_html(full_html=False, include_plotlyjs=False))
        f.write(fig3.to_html(full_html=False, include_plotlyjs=False))

    print(f"📊 Interactive dashboard saved to {DASHBOARD_FILE}")

# ---------- OPTIONAL ALERT HOOKS ----------
def send_slack_alert(text):
    """
    OPTIONAL: Implement Slack webhook here if you want real alerts.
    Example:
        import requests, os
        webhook = os.getenv('SLACK_WEBHOOK_URL')
        requests.post(webhook, json={'text': text})
    """
    pass

def maybe_alert(drift_report):
    if drift_report.get("status") == "drift_alert":
        msg = "🚨 LLM QA Drift Alert:\n" + "\n".join(drift_report["alerts"])
        # send_slack_alert(msg)  # uncomment if you wire Slack webhook
        print(msg)

# ---------- MAIN ----------
if __name__ == "__main__":
    df = pd.read_csv(INPUT_CSV)
    df = define_buckets(df)
    save_samples(df)

    labels_path = Path("human_labels.csv")
    if labels_path.exists():
        print("\n🔍 Running evaluation, logging, drift check, and dashboard generation ...")
        human_df = pd.read_csv(labels_path)
        grouped, overall = evaluate_predictions(df, human_df)
        timestamp = log_run(overall)
        drift_report = check_drift()
        maybe_alert(drift_report)
        build_dashboard(grouped, overall, drift_report)
        # Save a copy of the grouped metrics with timestamp for auditability
        grouped.assign(timestamp=timestamp).to_csv(OUTPUT_DIR / f"evaluation_by_product_channel_{timestamp}.csv", index=False)
        print("✅ Full pipeline complete.")
    else:
        print("\n⚠️ No human_labels.csv found — sampling done, awaiting labels.")

