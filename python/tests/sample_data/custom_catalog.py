"""An invented catalog that shares no channel, configuration or action with the built-in one."""

from pdstools.sample_data._spec import SampleSpec
from pdstools.sample_data.schema import (
    Action,
    ActionChannel,
    Channel,
    Configuration,
    Distribution,
    Predictor,
    PredictorGroup,
    Treatment,
)

SERVES = ("custom_catalog",)

CUSTOM_CHANNELS = (
    Channel(
        "Portal",
        "Inbound",
        0.03,
        12_000,
        None,
        "Invented self-service channel.",
        SERVES,
        target_lift=0.5,
        stable_auc=70.0,
        weekend_rate_multiplier=0.9,
        second_offer_probability=0.25,
    ),
    Channel("Kiosk", "Inbound", 0.05, 4_000, None, "Invented in-store channel.", SERVES),
    Channel("Push", "Outbound", 0.02, 9_000, None, "Invented notification channel.", SERVES, stable_auc=61.0),
    Channel(
        "Courier",
        "Outbound",
        0.04,
        None,
        54_600,
        "Invented low-volume channel with a fixed share of decisions.",
        SERVES,
        nba_arm=False,
        interaction_share=0.05,
    ),
)

CUSTOM_ROUTES = {
    "Portal": "Portal_Engagement",
    "Kiosk": "Kiosk_Accept",
    "Push": "Push_Tap_Rate",
    "Courier": "Courier_Accept",
}

_NUMERIC = Distribution("binned_numeric", (0.4, 0.25, 0.18, 0.1, 0.07), (0, 1, 3, 10, 30, 100))
_SYMBOLIC = Distribution("categorical", (0.55, 0.3, 0.15), values=("Bronze", "Silver", "Gold"))

CUSTOM_PREDICTORS = tuple(
    Predictor(
        name,
        family,
        data_type,
        True,
        None,
        _NUMERIC if data_type == "numeric" else _SYMBOLIC,
        0.02,
        "relationship",
        name,
        effect,
    )
    for name, family, data_type, effect in (
        ("Subscriber.TenureMonths", "customer", "numeric", 0.30),
        ("Subscriber.Tier", "customer", "symbolic", 0.25),
        ("Subscriber.MonthlySpend", "customer", "numeric", 0.20),
        ("Subscriber.Region", "customer", "symbolic", 0.10),
        ("Line.DataUsage", "account", "numeric", 0.22),
        ("Line.OpenTickets", "account", "numeric", 0.12),
        ("IH.Portal.Inbound.Clicked.DaysSince", "ih", "numeric", 0.18),
        ("Param.Tone", "param", "symbolic", 0.15),
    )
)

CUSTOM_GROUPS = tuple(
    PredictorGroup(family, f"Invented {family} fields.", SERVES, level)
    for family, level in (
        ("customer", "subject"),
        ("account", "subject"),
        ("ih", "interaction"),
        ("param", "interaction"),
    )
)

_CONTEXT_KEYS = ("Issue", "Group", "Name", "Direction", "Channel", "Treatment")
_PREDICTOR_IDS = tuple(p.id for p in CUSTOM_PREDICTORS)

CUSTOM_CONFIGURATIONS = (
    Configuration(
        "Portal_Engagement",
        "GradientBoost",
        _CONTEXT_KEYS,
        _PREDICTOR_IDS,
        0,
        True,
        "standard",
        "Invented Gradient Boost configuration.",
        SERVES,
        performance_plateau=70.0,
    ),
    *(
        Configuration(name, "NaiveBayes", _CONTEXT_KEYS, _PREDICTOR_IDS, 0, True, "standard", "Invented.", SERVES)
        for name in ("Kiosk_Accept", "Push_Tap_Rate", "Courier_Accept")
    ),
    Configuration(
        "AllChannels_Engagement",
        "NaiveBayes",
        _CONTEXT_KEYS[:-1],
        _PREDICTOR_IDS,
        0,
        True,
        "standard",
        "Invented multi-channel configuration.",
        SERVES,
        multi_channel=True,
    ),
)

# Issue, group, name, rate multiplier, volume weight and the number of treatments per channel.
_ACTIONS = (
    ("Grow", "Plans", "FamilyPlan", 1.2, 3.0, {"Portal": 2, "Kiosk": 1, "Push": 1}),
    ("Grow", "Plans", "DataBoost", 0.9, 2.0, {"Portal": 1, "Push": 2}),
    ("Grow", "Devices", "TradeIn", 1.1, 2.5, {"Portal": 2, "Kiosk": 2, "Courier": 1}),
    ("Grow", "Devices", "Accessories", 0.8, 1.0, {"Kiosk": 1, "Push": 1}),
    ("Care", "Support", "SetupHelp", 1.0, 2.0, {"Portal": 1, "Kiosk": 1, "Courier": 1}),
    ("Care", "Support", "BillExplainer", 1.3, 1.5, {"Portal": 2, "Push": 1}),
    ("Care", "Loyalty", "Anniversary", 0.7, 1.0, {"Push": 2, "Courier": 1}),
    ("Care", "Loyalty", "Referral", 1.0, 1.2, {"Portal": 1, "Kiosk": 2}),
)


def build_catalog(channels=CUSTOM_CHANNELS, routes=None):
    """Return the actions and treatments of the invented catalog for the given channels.

    ``routes`` maps a channel record to its configuration name; by default
    a channel routes by its name.
    """
    by_name = {}
    for channel in channels:
        by_name.setdefault(channel.name, []).append(channel)
    actions, treatments = [], []
    for issue, group, name, rate, weight, counts in _ACTIONS:
        action_id = f"A:{issue}/{group}/{name}"
        memberships = []
        for channel_name, count in counts.items():
            for channel in by_name.get(channel_name, ()):
                configuration = routes[channel] if routes else CUSTOM_ROUTES[channel.name]
                baseline = channel.baseline_probability * rate
                ids = []
                for index in range(count):
                    multiplier = 0.9 + 0.2 * index
                    treatment_id = f"T:{name}/{channel.name}/{channel.direction}/{index + 1}"
                    treatments.append(
                        Treatment(
                            treatment_id,
                            action_id,
                            f"{name}_{channel.name}_{channel.direction}_{index + 1}",
                            channel.name,
                            channel.direction,
                            configuration,
                            multiplier,
                            1 / count,
                            baseline * multiplier,
                        )
                    )
                    ids.append(treatment_id)
                memberships.append(
                    ActionChannel(channel.name, channel.direction, configuration, None, baseline, weight, tuple(ids))
                )
        actions.append(
            Action(action_id, issue, group, name, 0, None, rate, None, tuple(memberships), "Invented action.", SERVES)
        )
    return tuple(actions), tuple(treatments)


def custom_specification(**changes) -> SampleSpec:
    """Return the invented catalog as a control specification without any story."""
    actions, treatments = build_catalog()
    fields = {
        "channels": CUSTOM_CHANNELS,
        "configurations": CUSTOM_CONFIGURATIONS,
        "actions": actions,
        "treatments": treatments,
        "predictors": CUSTOM_PREDICTORS,
        "predictor_groups": CUSTOM_GROUPS,
        "stories": (),
        "cases": (),
    }
    return SampleSpec(**{**fields, **changes})


KIOSK_OUTBOUND = Channel("Kiosk", "Outbound", 0.035, 700, None, "Invented: the in-store channel, outbound.", SERVES)


def dual_direction_specification(**changes) -> SampleSpec:
    """Return the invented catalog with the Kiosk channel in both directions."""
    channels = (*CUSTOM_CHANNELS, KIOSK_OUTBOUND)
    routes = {channel: CUSTOM_ROUTES[channel.name] for channel in CUSTOM_CHANNELS}
    routes[KIOSK_OUTBOUND] = "Kiosk_Outbound_Accept"
    outbound = Configuration(
        "Kiosk_Outbound_Accept", "NaiveBayes", _CONTEXT_KEYS, _PREDICTOR_IDS, 0, True, "standard", "Invented.", SERVES
    )
    actions, treatments = build_catalog(channels, routes)
    fields = {
        "channels": channels,
        "configurations": (*CUSTOM_CONFIGURATIONS, outbound),
        "actions": actions,
        "treatments": treatments,
    }
    return custom_specification(**{**fields, **changes})
