from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def generate_merchant_dataset(n_merchants: int = 80000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    business_sectors = np.array(["retail", "food_beverage", "electronics", "pharmacy", "services"])
    regions = np.array(["cairo", "giza", "alexandria", "delta", "upper_egypt"])
    tiers = np.array(["starter", "growth", "enterprise"])

    sector = rng.choice(business_sectors, size=n_merchants, p=[0.30, 0.25, 0.15, 0.15, 0.15])
    region = rng.choice(regions, size=n_merchants, p=[0.35, 0.20, 0.15, 0.18, 0.12])
    tier = rng.choice(tiers, size=n_merchants, p=[0.50, 0.35, 0.15])

    tenure_months = rng.integers(2, 73, size=n_merchants)
    monthly_gmv = np.round(rng.lognormal(mean=10.3, sigma=0.75, size=n_merchants), 2)
    credit_limit = np.round(monthly_gmv * rng.uniform(0.35, 1.45, size=n_merchants), 2)
    utilized_amount = np.round(credit_limit * np.clip(rng.beta(2.2, 2.5, size=n_merchants), 0.05, 0.99), 2)

    late_payments_6m = rng.poisson(lam=0.9, size=n_merchants)
    avg_settlement_delay_days = np.round(
        np.clip(rng.gamma(shape=2.0, scale=3.2, size=n_merchants) + late_payments_6m * 1.4, 0, 60),
        1,
    )
    refund_rate = np.round(
        np.clip(rng.beta(1.5, 28.0, size=n_merchants) + (sector == "electronics") * 0.02, 0.0, 0.45),
        4,
    )
    chargeback_count_12m = rng.poisson(lam=0.35, size=n_merchants)
    active_days_30d = rng.integers(5, 31, size=n_merchants)
    order_volume_30d = rng.integers(15, 2500, size=n_merchants)
    cash_buffer_ratio = np.round(
        np.clip(rng.normal(loc=0.42, scale=0.22, size=n_merchants), 0.02, 1.50),
        3,
    )
    interest_rate_apr = np.round(
        np.clip(0.24 - (tenure_months / 72.0) * 0.06 + rng.normal(0, 0.02, size=n_merchants), 0.12, 0.36),
        4,
    )

    utilization_ratio = utilized_amount / np.maximum(credit_limit, 1.0)
    exposure_to_gmv = utilized_amount / np.maximum(monthly_gmv, 1.0)

    logit = (
        -2.35
        + 1.85 * np.maximum(utilization_ratio - 0.70, 0.0)
        + 1.10 * np.maximum(exposure_to_gmv - 0.80, 0.0)
        + 0.42 * late_payments_6m
        + 0.045 * avg_settlement_delay_days
        + 5.50 * refund_rate
        + 0.28 * chargeback_count_12m
        - 0.018 * tenure_months
        - 0.035 * active_days_30d
        - 1.35 * cash_buffer_ratio
    )
    default_prob = 1.0 / (1.0 + np.exp(-logit))
    default_flag = rng.binomial(1, default_prob, size=n_merchants)

    expected_margin_if_safe = np.round(utilized_amount * (interest_rate_apr / 12.0) * 3.0, 2)
    loss_given_default = np.round(
        utilized_amount * np.clip(0.55 + 0.25 * utilization_ratio - 0.20 * cash_buffer_ratio, 0.20, 0.90),
        2,
    )
    intervention_cost = np.round(45.0 + 0.015 * credit_limit, 2)

    df = pd.DataFrame(
        {
            "sector": sector,
            "region": region,
            "tier": tier,
            "tenure_months": tenure_months,
            "monthly_gmv": monthly_gmv,
            "credit_limit": credit_limit,
            "utilized_amount": utilized_amount,
            "late_payments_6m": late_payments_6m,
            "avg_settlement_delay_days": avg_settlement_delay_days,
            "refund_rate": refund_rate,
            "chargeback_count_12m": chargeback_count_12m,
            "active_days_30d": active_days_30d,
            "order_volume_30d": order_volume_30d,
            "cash_buffer_ratio": cash_buffer_ratio,
            "interest_rate_apr": interest_rate_apr,
            "expected_margin_if_safe": expected_margin_if_safe,
            "loss_given_default": loss_given_default,
            "intervention_cost": intervention_cost,
            "default_flag": default_flag,
        }
    )

    for col, rate in [("avg_settlement_delay_days", 0.03), ("cash_buffer_ratio", 0.04), ("refund_rate", 0.02)]:
        mask = rng.random(n_merchants) < rate
        df.loc[mask, col] = np.nan

    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    eps = 1e-6

    out["utilization_ratio"] = out["utilized_amount"] / (out["credit_limit"] + eps)
    out["available_credit_ratio"] = (out["credit_limit"] - out["utilized_amount"]) / (out["credit_limit"] + eps)
    out["exposure_to_gmv"] = out["utilized_amount"] / (out["monthly_gmv"] + eps)
    out["limit_to_gmv"] = out["credit_limit"] / (out["monthly_gmv"] + eps)
    out["avg_ticket_size"] = out["monthly_gmv"] / (out["order_volume_30d"] + 1.0)
    out["orders_per_active_day"] = out["order_volume_30d"] / (out["active_days_30d"] + eps)
    out["activity_ratio_30d"] = out["active_days_30d"] / 30.0

    out["late_payment_rate_6m"] = out["late_payments_6m"] / np.maximum(out["tenure_months"], 1) * 6.0
    out["chargeback_rate_12m"] = out["chargeback_count_12m"] / np.maximum(out["tenure_months"], 1) * 12.0
    out["stress_index"] = (
        out["utilization_ratio"] * (1.0 + out["late_payments_6m"]) * (1.0 + out["refund_rate"] * 10.0)
    )
    out["liquidity_cushion_score"] = out["cash_buffer_ratio"] * np.log1p(out["tenure_months"]) * out["activity_ratio_30d"]
    out["lgd_to_margin_ratio"] = out["loss_given_default"] / (out["expected_margin_if_safe"] + 1.0)
    out["intervention_to_lgd_ratio"] = out["intervention_cost"] / (out["loss_given_default"] + 1.0)

    out["log_monthly_gmv"] = np.log1p(np.maximum(out["monthly_gmv"], 0.0))
    out["log_credit_limit"] = np.log1p(np.maximum(out["credit_limit"], 0.0))
    out["log_utilized_amount"] = np.log1p(np.maximum(out["utilized_amount"], 0.0))
    out["log_loss_given_default"] = np.log1p(np.maximum(out["loss_given_default"], 0.0))

    out["delay_x_utilization"] = out["avg_settlement_delay_days"].fillna(0.0) * out["utilization_ratio"]
    out["refund_x_chargeback"] = out["refund_rate"].fillna(0.0) * (out["chargeback_count_12m"] + 1.0)
    out["tenure_x_activity"] = out["tenure_months"] * out["activity_ratio_30d"]
    out["high_util_flag"] = (out["utilization_ratio"] > 0.80).astype(int)
    out["severe_delay_flag"] = (out["avg_settlement_delay_days"].fillna(0.0) > 10.0).astype(int)
    out["multi_late_flag"] = (out["late_payments_6m"] >= 2).astype(int)
    out["low_buffer_flag"] = (out["cash_buffer_ratio"].fillna(0.0) < 0.25).astype(int)
    out["high_refund_flag"] = (out["refund_rate"].fillna(0.0) > 0.06).astype(int)
    out["high_chargeback_flag"] = (out["chargeback_count_12m"] >= 1).astype(int)
    out["new_merchant_flag"] = (out["tenure_months"] <= 6).astype(int)
    out["mature_merchant_flag"] = (out["tenure_months"] >= 36).astype(int)

    out["gmv_per_tenure"] = out["monthly_gmv"] / (out["tenure_months"] + 1.0)
    out["margin_per_dollar_limit"] = out["expected_margin_if_safe"] / (out["credit_limit"] + eps)
    out["lgd_per_dollar_limit"] = out["loss_given_default"] / (out["credit_limit"] + eps)
    out["net_unprotected_risk"] = out["loss_given_default"] - out["expected_margin_if_safe"]
    out["sqrt_order_volume"] = np.sqrt(np.maximum(out["order_volume_30d"], 0))
    out["sqrt_monthly_gmv"] = np.sqrt(np.maximum(out["monthly_gmv"], 0.0))
    out["util_squared"] = out["utilization_ratio"] ** 2
    out["delay_squared"] = (out["avg_settlement_delay_days"].fillna(0.0) / 10.0) ** 2
    out["buffer_to_exposure"] = out["cash_buffer_ratio"].fillna(0.0) / (out["exposure_to_gmv"] + 0.05)
    out["apr_x_utilization"] = out["interest_rate_apr"] * out["utilization_ratio"]
    out["intervention_efficiency"] = out["loss_given_default"] / (out["intervention_cost"] + 1.0)
    out["composite_risk_proxy"] = (
        0.30 * out["high_util_flag"]
        + 0.25 * out["severe_delay_flag"]
        + 0.20 * out["multi_late_flag"]
        + 0.15 * out["low_buffer_flag"]
        + 0.10 * out["high_chargeback_flag"]
    )

    return out


def evaluate_profit_curve(
    y_true: np.ndarray,
    proba_default: np.ndarray,
    lgd: np.ndarray,
    expected_margin: np.ndarray,
    intervention_cost: np.ndarray,
    mitigation_effectiveness: float = 0.65,
) -> tuple[float, float, float]:
    thresholds = np.linspace(0.10, 0.80, 71)
    best_thresh = 0.50
    best_profit = -np.inf
    baseline_profit = float(np.sum((1 - y_true) * expected_margin - y_true * lgd))

    for t in thresholds:
        action = (proba_default >= t).astype(float)
        profit_if_default = (
            action * (mitigation_effectiveness * lgd - (1.0 - mitigation_effectiveness) * expected_margin - intervention_cost)
            + (1.0 - action) * (-lgd)
        )
        profit_if_safe = action * (expected_margin * 0.85 - intervention_cost) + (1.0 - action) * expected_margin
        total_profit = float(np.sum(y_true * profit_if_default + (1.0 - y_true) * profit_if_safe))

        if total_profit > best_profit:
            best_profit = total_profit
            best_thresh = float(t)

    net_lift = best_profit - baseline_profit
    return best_thresh, best_profit, net_lift


def main() -> None:
    raw_df = generate_merchant_dataset(n_merchants=80000, seed=42)
    featured_df = add_engineered_features(raw_df)

    target_col = "default_flag"
    financial_cols = ["expected_margin_if_safe", "loss_given_default", "intervention_cost"]
    feature_cols = [c for c in featured_df.columns if c not in [target_col] + financial_cols]

    X = featured_df[feature_cols]
    y = featured_df[target_col].to_numpy()
    fin_data = featured_df[financial_cols]

    X_train, X_test, y_train, y_test, fin_train, fin_test = train_test_split(
        X,
        y,
        fin_data,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )

    categorical_onehot = ["sector", "region"]
    categorical_ordinal = ["tier"]
    numeric_cols = [c for c in feature_cols if c not in categorical_onehot + categorical_ordinal]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    onehot_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    ordinal_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ord", OrdinalEncoder(categories=[["starter", "growth", "enterprise"]])),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("ohe", onehot_pipe, categorical_onehot),
            ("ord", ordinal_pipe, categorical_ordinal),
        ],
        remainder="drop",
    )

    model = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=250,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        l2_regularization=1.0,
        random_state=42,
    )

    clf_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    clf_pipeline.fit(X_train, y_train)
    val_proba = clf_pipeline.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, val_proba)

    best_t, best_profit, net_lift = evaluate_profit_curve(
        y_true=y_test,
        proba_default=val_proba,
        lgd=fin_test["loss_given_default"].to_numpy(),
        expected_margin=fin_test["expected_margin_if_safe"].to_numpy(),
        intervention_cost=fin_test["intervention_cost"].to_numpy(),
        mitigation_effectiveness=0.65,
    )

    preds_at_best_t = (val_proba >= best_t).astype(int)
    prec = precision_score(y_test, preds_at_best_t, zero_division=0)
    rec = recall_score(y_test, preds_at_best_t, zero_division=0)

    scale_factor = 100000.0 / len(y_test)
    annualized_lift = net_lift * scale_factor * 4.0

    print(f"Engineered features count: {len(feature_cols)}")
    print(f"Test ROC AUC: {roc_auc:.4f}")
    print(f"Optimal Decision Threshold: {best_t:.2f}")
    print(f"Precision at threshold: {prec:.4f} | Recall at threshold: {rec:.4f}")
    print(f"Test Set Net Profit Lift: ${net_lift:,.2f}")
    print(f"Estimated Annualized Portfolio Lift (100K merchants): ${annualized_lift:,.2f}")


if __name__ == "__main__":
    main();