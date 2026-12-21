"""Canonical timed stories shared by all future sample views."""

from .schema import ModelCase, SeededCases, Story

STORIES = (
    Story(
        name="email_feed_dip",
        channel="Email",
        technique="NaiveBayes",
        start_day=112,
        duration_days=14,
        recovery_days=21,
        ctr_multiplier=0.65,
        positive_only=False,
        rationale="A two-week feed-quality problem in weeks 17-18, followed by recovery.",
        serves=("performance_trend", "success_rate", "prediction_lift"),
    ),
    Story(
        name="email_positive_only",
        channel="Email",
        technique="NaiveBayes",
        start_day=14,
        duration_days=7,
        recovery_days=7,
        ctr_multiplier=1,
        positive_only=True,
        rationale="Delayed negative feedback in week 3 produces a 100% measured weekly success rate.",
        serves=("success_rate_anomalies", "response_loop_guidance"),
    ),
    Story(
        name="mobile_positive_only",
        channel="Mobile",
        technique="NaiveBayes",
        start_day=49,
        duration_days=7,
        recovery_days=7,
        ctr_multiplier=1,
        positive_only=True,
        rationale="Week 8 exercises the response-loop marker in the default Mobile NB Model Report.",
        serves=("success_rate_anomalies", "model_report"),
    ),
    Story(
        name="web_positive_only",
        channel="Web",
        technique="GradientBoost",
        start_day=133,
        duration_days=7,
        recovery_days=7,
        ctr_multiplier=1,
        positive_only=True,
        rationale="One week-20 event spans both Web AGB configurations without adding extra channel-level markers.",
        serves=("success_rate_anomalies", "specialized_models"),
    ),
)

CASES = (
    ModelCase(
        kind="hidden_name",
        action_id="Sales/CreditCards/CashbackCard",
        channel="Web",
        direction="Inbound",
        treatment_ids=(
            "Sales/CreditCards/CashbackCard/Web/Inline",
            "Sales/CreditCards/CashbackCard/Web/Compact",
        ),
    ),
    ModelCase(kind="hidden_group", action_id="Sales/CreditCards/TravelCard", channel="Mobile", direction="Inbound"),
    ModelCase(
        kind="empty_group",
        action_id="Risk/FraudAwareness/SecureBankingTips",
        channel="Web",
        direction="Inbound",
        treatment_ids=("Risk/FraudAwareness/SecureBankingTips/Web/Hero",),
    ),
    ModelCase(
        kind="empty_group",
        action_id="Risk/FraudAwareness/TransactionAlertGuide",
        channel="Web",
        direction="Inbound",
        treatment_ids=("Risk/FraudAwareness/TransactionAlertGuide/Web/Hero",),
    ),
    ModelCase(
        kind="empty_group",
        action_id="Service/Digital/BiometricLoginGuide",
        channel="Email",
        direction="Outbound",
        treatment_ids=("Service/Digital/BiometricLoginGuide/Email/Short",),
    ),
    ModelCase(
        kind="showcase",
        action_id="Sales/Savings/SavingsReview",
        channel="Mobile",
        direction="Inbound",
        treatment_ids=("Sales/Savings/SavingsReview/Mobile/Card",),
        configuration="Mobile_Click_Through_Rate",
    ),
    SeededCases(stuck=12, weak=12, overfit=4, channels=("Web", "Email")),
)
"""Standing defects on models: naming, quality and the default Model Report example."""
