"""Deterministic recommendation rules. Pure functions: same inputs, same output.

Nothing here calls the network or an LLM. The forecast is only used to say
which part of the supplied window is *relatively* lower or higher in the
model, and what the model shows at the times in the user's own routine.
It never labels a time "safe".
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime, time, timedelta
from typing import Any

from .common import is_number, parse_time
from .texts import CHECKLIST_SOURCE, GENERAL_LIMITATION

__all__ = ["GENERAL_LIMITATION"]  # re-exported: it started life in this module

GETTING_AROUND = "Getting around"
AT_HOME = "At home"
DAILY_ACTIVITIES = "Daily activities"
CATEGORIES = (GETTING_AROUND, AT_HOME, DAILY_ACTIVITIES)

COMMUTE_MODES = {
    "car": "Private car",
    "motorcycle": "Motorcycle",
    "bus": "Bus",
    "metro_train": "Metro/train",
    "walk_cycle": "Walking/cycling",
    "wfh": "Work from home",
    "other": "Other",
}
EXERCISE_OPTIONS = {"outdoors": "Outdoors", "indoors": "Indoors", "none": "No regular routine"}
PURIFIER_OPTIONS = {"yes": "Yes", "no": "No", "unsure": "Not sure"}
EXERCISE_TIME_OPTIONS = {"morning": "Morning (6–9)", "midday": "Midday (10–15)",
                         "evening": "Evening (16–20)", "flexible": "Flexible"}
EXERCISE_SLOTS = {"morning": (6, 9), "midday": (10, 15), "evening": (16, 20)}
COOKING_OPTIONS = {"gas": "Gas (LPG/PNG)", "electric": "Electric/induction",
                   "biomass": "Wood, charcoal or other solid fuel", "unsure": "Prefer not to say"}
HOUSEHOLD_OPTIONS = {"children": "Young children", "older_adults": "Older adults",
                     "sensitive": "Someone more sensitive to air pollution"}
INDOOR_SOURCE_OPTIONS = {"smoking": "Indoor smoking", "incense": "Incense, agarbatti or dhoop",
                         "candles": "Candles", "waste_burning": "Burning of waste or leaves at home or nearby"}
STRUGGLE_OPTIONS = {"commute": "Smoggy air on my commute", "cooking": "Smoke or fumes while cooking",
                    "indoor_air": "Dust or smog getting indoors",
                    "exercise": "Staying active without breathing polluted air"}

DEFAULT_PREFS: dict[str, Any] = {
    "commute_mode": "car",
    "departure_time": "08:30",
    "exercise": "outdoors",
    "distance_km": None,
    "purifier": "unsure",
    "exercise_time": "flexible",
    "cooking": "unsure",
    "household": [],
    "indoor_sources": [],
    "struggles": [],
}
MAX_DISTANCE_KM = 300.0
LONG_TRIP_KM = 10.0   # a daily trip at least this long gets the "long commute" advice
SHORT_TRIP_KM = 3.0   # a trip at most this long is a candidate for walking or cycling
MAX_RECOMMENDATIONS = 5

# Forecast analysis thresholds (see analyze_forecast).
HORIZON_HOURS = 24
WINDOW_HOURS = 3
MIN_VALID_POINTS = 12
MIN_WINDOWS = 2                 # need at least two windows to call one lower and one higher
MIN_SLOT_POINTS = 2             # an exercise slot needs this many valid hours to be averaged
DAYTIME_FIRST_START_HOUR = 6    # windows must start 06:00-19:00 so they end by 22:00
DAYTIME_LAST_START_HOUR = 19
MIN_REL_DIFFERENCE = 0.25       # lower window must be >=25% below the higher one
MIN_ABS_DIFFERENCE = {"us_aqi": 10.0, "pm2_5": 5.0}  # in the metric's own units
METRIC_LABELS = {"us_aqi": "US AQI", "pm2_5": "PM2.5"}


# --------------------------------------------------------------------------- #
# Preferences
# --------------------------------------------------------------------------- #
def _choice_list(value: object, options: dict[str, str], name: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple, set)):
        raise ValueError(f"{name} must be a list.")
    if any(item not in options for item in value):
        raise ValueError(f"Unknown value in {name}.")
    return [key for key in options if key in value]  # canonical order, no duplicates


def _check_option(value: object, options: dict[str, str], message: str) -> str:
    if value not in options:
        raise ValueError(message)
    return str(value)


def _normalise_departure(value: object) -> str:
    if isinstance(value, time):
        value = value.strftime("%H:%M")
    try:
        return datetime.strptime(str(value), "%H:%M").strftime("%H:%M")
    except ValueError:
        raise ValueError("Departure time must look like HH:MM.") from None


def _normalise_distance(value: object) -> float | None:
    """Validated distance in km; None when not given (None or 0)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Commute distance must be a number.")
    if value < 0:
        raise ValueError("Commute distance cannot be negative.")
    if value > MAX_DISTANCE_KM:
        raise ValueError(f"Commute distance must be at most {MAX_DISTANCE_KM:.0f} km.")
    return float(value) or None  # 0 means "not given"


def validate_preferences(prefs: dict[str, Any]) -> dict[str, Any]:
    """Return a cleaned copy of the household preferences or raise ValueError."""
    merged = {**DEFAULT_PREFS, **(prefs or {})}
    return {
        "commute_mode": _check_option(merged["commute_mode"], COMMUTE_MODES, "Unknown commute mode."),
        "departure_time": _normalise_departure(merged["departure_time"]),
        "exercise": _check_option(merged["exercise"], EXERCISE_OPTIONS, "Unknown exercise preference."),
        "exercise_time": _check_option(merged["exercise_time"], EXERCISE_TIME_OPTIONS, "Unknown exercise time."),
        "distance_km": _normalise_distance(merged["distance_km"]),
        "purifier": _check_option(merged["purifier"], PURIFIER_OPTIONS, "Unknown air-purifier answer."),
        "cooking": _check_option(merged["cooking"], COOKING_OPTIONS, "Unknown cooking answer."),
        "household": _choice_list(merged["household"], HOUSEHOLD_OPTIONS, "household"),
        "indoor_sources": _choice_list(merged["indoor_sources"], INDOOR_SOURCE_OPTIONS, "indoor_sources"),
        "struggles": _choice_list(merged["struggles"], STRUGGLE_OPTIONS, "struggles"),
    }


# --------------------------------------------------------------------------- #
# Forecast analysis
# --------------------------------------------------------------------------- #
def describe(metric: str, value: float) -> str:
    """'US AQI about 95' or 'PM2.5 about 33.5 μg/m³'."""
    label = METRIC_LABELS[metric]
    return f"{label} about {value:.0f}" if metric == "us_aqi" else f"{label} about {value:.1f} μg/m³"


def _window(start: datetime, avg: float) -> dict[str, Any]:
    end = start + timedelta(hours=WINDOW_HOURS)
    return {"start": start.strftime("%Y-%m-%dT%H:%M"), "end": end.strftime("%Y-%m-%dT%H:%M"),
            "avg": round(avg, 1), "label": f"{start:%a %H:%M}–{end:%H:%M}"}


def _series(hourly: list | None, metric: str) -> dict[datetime, float]:
    """Valid (time -> value) points from the first HORIZON_HOURS rows; malformed rows are skipped."""
    values: dict[datetime, float] = {}
    for row in (hourly or [])[:HORIZON_HOURS]:
        if not isinstance(row, dict):
            continue
        t, v = parse_time(row.get("time")), row.get(metric)
        if t is not None and is_number(v):
            values[t] = float(v)
    return values


def _analyze(hourly: list | None, metric: str) -> dict[str, Any]:
    result: dict[str, Any] = {"metric": metric, "label": METRIC_LABELS[metric], "status": "insufficient",
                              "clear_difference": False, "lower": None, "higher": None, "n_valid": 0}
    values = _series(hourly, metric)
    result["n_valid"] = len(values)
    if len(values) < MIN_VALID_POINTS:
        return result

    windows = []
    for start in sorted(values):
        if not DAYTIME_FIRST_START_HOUR <= start.hour <= DAYTIME_LAST_START_HOUR:
            continue
        hours = [start + timedelta(hours=i) for i in range(WINDOW_HOURS)]
        if all(h in values for h in hours):
            windows.append((start, sum(values[h] for h in hours) / WINDOW_HOURS))
    if len(windows) < MIN_WINDOWS:
        return result

    low = min(windows, key=lambda w: (w[1], w[0]))
    high = max(windows, key=lambda w: (w[1], -w[0].timestamp()))
    diff = high[1] - low[1]
    overlap = abs((high[0] - low[0]).total_seconds()) < WINDOW_HOURS * 3600
    result["status"] = "flat"
    if diff >= MIN_ABS_DIFFERENCE[metric] and diff / high[1] >= MIN_REL_DIFFERENCE and not overlap:
        result.update(status="ok", clear_difference=True,
                      lower=_window(low[0], low[1]), higher=_window(high[0], high[1]))
    return result


def analyze_forecast(hourly: list | None, metric: str | None = None) -> dict[str, Any]:
    """Find the relatively lower and higher 3-hour windows (06:00-22:00) in the next 24 hours.

    The headline metric is the US AQI when enough valid hourly values exist,
    otherwise PM2.5. Status is "insufficient" (too few valid points, so no
    window is named), "flat" (no clear difference) or "ok" (clear difference;
    ``lower`` and ``higher`` are set). Points without a parsable time or a
    numeric value are ignored, so missing timestamps can never produce a window.
    """
    if metric is not None:
        return _analyze(hourly, metric)
    primary = _analyze(hourly, "us_aqi")
    if primary["status"] != "insufficient":
        return primary
    fallback = _analyze(hourly, "pm2_5")
    return fallback if fallback["status"] != "insufficient" else primary


def _at_hour(hourly: list | None, metric: str, hour: int) -> tuple[datetime, float] | None:
    """First valid forecast point in the next 24 h at the given clock hour."""
    for t, v in sorted(_series(hourly, metric).items()):
        if t.hour == hour:
            return t, v
    return None


def _value_at_hour(hourly: list | None, metric: str, hour: int) -> float | None:
    hit = _at_hour(hourly, metric, hour)
    return hit[1] if hit else None


def _slot_avg(hourly: list | None, metric: str, first_hour: int, last_hour: int) -> float | None:
    vals = [v for t, v in _series(hourly, metric).items() if first_hour <= t.hour <= last_hour]
    return sum(vals) / len(vals) if len(vals) >= MIN_SLOT_POINTS else None


def _departure_in_higher_window(hourly: list | None, departure: str, analysis: dict[str, Any]) -> bool:
    if not analysis["clear_difference"]:
        return False
    hit = _at_hour(hourly, analysis["metric"], int(departure[:2]))
    start, end = parse_time(analysis["higher"]["start"]), parse_time(analysis["higher"]["end"])
    return hit is not None and start is not None and end is not None and start <= hit[0] < end


def _is_clearly_above(analysis: dict[str, Any], value: float) -> bool:
    """Is `value` clearly above the lower window, by the same rule used to find windows?"""
    gap = value - analysis["lower"]["avg"]
    return gap >= MIN_ABS_DIFFERENCE[analysis["metric"]] and value > 0 and gap / value >= MIN_REL_DIFFERENCE


# --------------------------------------------------------------------------- #
# Journey summary: ties the forecast to the user's own routine
# --------------------------------------------------------------------------- #
_TRIP_NOUN = {"car": "drive", "motorcycle": "ride", "bus": "bus journey", "metro_train": "metro/train journey",
              "walk_cycle": "walk or cycle", "other": "trip"}
_SOURCE_SHORT = {"smoking": "indoor smoking", "incense": "incense or dhoop", "candles": "candles",
                 "waste_burning": "burning waste or leaves"}


def _trip(prefs: dict[str, Any]) -> str:
    noun, dist = _TRIP_NOUN[prefs["commute_mode"]], prefs["distance_km"]
    return f"your {dist:g} km {noun}" if dist else f"your {noun}"


def _commute_line(prefs: dict[str, Any], hourly: list | None, analysis: dict[str, Any]) -> str:
    if prefs["commute_mode"] == "wfh":
        return ("**Work from home:** there is no commute to plan around, so most of your hours are indoors "
                "and the plan focuses on your home air and daily activities.")
    metric = analysis["metric"]
    dist = f", about {prefs['distance_km']:g} km each way" if prefs["distance_km"] else ""
    line = f"**Commute:** {COMMUTE_MODES[prefs['commute_mode']]}{dist}, leaving around {prefs['departure_time']}."
    dep = _value_at_hour(hourly, metric, int(prefs["departure_time"][:2]))
    if dep is None:
        return line
    line += f" The model puts {describe(metric, dep)} at that time"
    if analysis["clear_difference"]:
        return line + (f", compared with {describe(metric, analysis['lower']['avg'])} "
                       f"in the relatively lower period ({analysis['lower']['label']}).")
    return line + "."


def _exercise_line(prefs: dict[str, Any], hourly: list | None, analysis: dict[str, Any]) -> str | None:
    if prefs["exercise"] == "indoors":
        return "**Exercise:** indoors, so the main exposure to manage is the air in your home and on your trips."
    if prefs["exercise"] != "outdoors":
        return None
    slot = EXERCISE_SLOTS.get(prefs["exercise_time"])
    avg = _slot_avg(hourly, analysis["metric"], *slot) if slot else None
    if avg is not None:
        return (f"**Outdoor exercise:** your usual {prefs['exercise_time']} session falls where the model "
                f"shows {describe(analysis['metric'], avg)}.")
    return ("**Outdoor exercise:** your timing is flexible, so the relatively lower period (if the "
            "forecast shows one) is the one to aim for.")


def _household_lines(prefs: dict[str, Any]) -> list[str]:
    lines = []
    home = ["cooking with solid fuel"] if prefs["cooking"] == "biomass" else []
    home += [_SOURCE_SHORT[k] for k in prefs["indoor_sources"]]
    if home:
        lines.append(f"**At home:** you mentioned {', '.join(home)}; "
                     "these are indoor sources you can control directly.")
    if prefs["household"]:
        names = ", ".join(HOUSEHOLD_OPTIONS[k].lower() for k in prefs["household"])
        lines.append(f"**Household:** {names}, so the plan leans cautious on outdoor time.")
    if prefs["struggles"]:
        names = "; ".join(STRUGGLE_OPTIONS[k].lower() for k in prefs["struggles"])
        lines.append(f"**You asked us to focus on:** {names}.")
    return lines


def build_journey(prefs: dict[str, Any], hourly: list | None) -> list[str]:
    """A few Markdown lines describing what the forecast looks like for this household's own day."""
    prefs = validate_preferences(prefs)
    analysis = analyze_forecast(hourly)
    lines = [_commute_line(prefs, hourly, analysis), _exercise_line(prefs, hourly, analysis)]
    return [line for line in lines if line] + _household_lines(prefs)


# --------------------------------------------------------------------------- #
# Recommendation candidates
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Recommendation:
    """One candidate action. `priority` orders candidates (lower first) and is not part of the public output."""

    id: str
    category: str
    title: str
    action: str
    reason: str
    expected_direction_of_impact: str
    effort: str
    cost: str
    caveat: str
    priority: int

    def public(self) -> dict[str, str]:
        """The dict handed to the UI and the LLM context."""
        data = asdict(self)
        del data["priority"]
        return data


def _boost(prefs: dict[str, Any], concern: str) -> int:
    """A concern the user selected moves a matching recommendation one place up the list."""
    return -1 if concern in prefs["struggles"] else 0


@dataclass(frozen=True)
class _Trip:
    """What the transport rules need to know about the user's commute and the forecast."""

    text: str
    departure: str
    boost: int
    is_long: bool
    in_higher_window: bool
    departure_note: str


def _trip_info(prefs: dict[str, Any], hourly: list | None, analysis: dict[str, Any]) -> _Trip:
    departure = prefs["departure_time"]
    distance = prefs["distance_km"]
    value = _value_at_hour(hourly, analysis["metric"], int(departure[:2]))
    return _Trip(
        text=_trip(prefs),
        departure=departure,
        boost=_boost(prefs, "commute"),
        is_long=distance is not None and distance >= LONG_TRIP_KM,
        in_higher_window=_departure_in_higher_window(hourly, departure, analysis),
        departure_note=f" (the model shows {describe(analysis['metric'], value)} then)" if value is not None else "",
    )


def _flex_departure(trip: _Trip, analysis: dict[str, Any]) -> Recommendation:
    return Recommendation(
        id="flex_departure", category=GETTING_AROUND, title="Shift trip timing if you can",
        action=("If your schedule is flexible, consider travelling closer to the relatively lower forecast period "
                f"({analysis['lower']['label']})."),
        reason=(f"Your usual {trip.departure} departure{trip.departure_note} falls in the period the model "
                f"forecasts as relatively higher for {analysis['label']}."),
        expected_direction_of_impact="May reduce the time you spend travelling during a higher modelled period.",
        effort="medium", cost="free",
        caveat=("Only worth doing if work or school hours allow it; the difference is between forecast periods, "
                "not a safety guarantee."),
        priority=1)


def _vehicle_recommendations(prefs: dict[str, Any], trip: _Trip) -> list[Recommendation]:
    mode, distance, p = prefs["commute_mode"], prefs["distance_km"], 2 + trip.boost
    if trip.is_long:
        why = (f"A long daily trip like {trip.text} adds up quickly, so swapping even some days for shared "
               "transport matters most.")
    else:
        why = (f"{trip.text.capitalize()} adds traffic exhaust every day it is made; fewer vehicles and fewer "
               "stop-start trips mean less of it.")
    out = [Recommendation(
        id="shared_transport", category=GETTING_AROUND, title="Share, switch or combine trips",
        action=("Where a bus, metro, train or carpool is practical for your route, use it for some trips; combine "
                "errands into one loop and skip optional short trips."),
        reason=why,
        expected_direction_of_impact=("May reduce per-person transport emissions, depending on how full the "
                                      "vehicle is and what it replaces."),
        effort="medium", cost="low-cost",
        caveat=("Only if a suitable service exists near you and fits your schedule; keep your current option if "
                "it does not."),
        priority=p)]
    if mode == "car" and (trip.is_long or trip.boost):
        out.append(Recommendation(
            id="in_vehicle_air", category=GETTING_AROUND, title="Look after the air inside your car",
            action=("In slow, heavy traffic set the ventilation to recirculate, keep the cabin air filter clean or "
                    "replaced, and switch back to fresh air once the road clears."),
            reason=(f"On {trip.text}, exhaust from the vehicles around you can enter the cabin through the "
                    "fresh-air intake."),
            expected_direction_of_impact="May reduce how much traffic exhaust gets into the cabin during the drive.",
            effort="low", cost="low-cost",
            caveat="Effect varies by car. Stale air builds up if recirculate is left on for long.",
            priority=p))
    if mode == "motorcycle":
        out.append(Recommendation(
            id="rider_exposure", category=GETTING_AROUND, title="Reduce exposure while riding",
            action=("Where it is safe, use less congested side roads and avoid waiting directly behind buses and "
                    "trucks. If you wear a mask, a well-fitted N95/FFP2-type respirator filters particles far "
                    "better than a cloth or surgical mask."),
            reason=(f"On {trip.text} you breathe traffic exhaust directly, with no cabin between you and the "
                    "road."),
            expected_direction_of_impact="May reduce the particles you breathe in during the ride.",
            effort="low", cost="low-cost",
            caveat=("Fit matters and respirators can be uncomfortable on long rides. Never take a less safe or "
                    "much longer route just to cut exposure."),
            priority=p))
    if distance is not None and distance <= SHORT_TRIP_KM and not trip.in_higher_window:
        out.append(Recommendation(
            id="short_trip_active", category=GETTING_AROUND,
            title="Consider walking or cycling for very short trips",
            action=(f"For a trip of about {SHORT_TRIP_KM:g} km or less like {trip.text}, walking or cycling on "
                    "quieter streets could replace the vehicle."),
            reason="Short vehicle trips contribute emissions without saving much time.",
            expected_direction_of_impact="Removes your own vehicle emissions for that trip.",
            effort="medium", cost="free",
            caveat=("Only where there is a safe route away from heavy traffic, and not if you are unwell or the "
                    "weather is poor."),
            priority=2))
    return out


def _other_mode_recommendation(prefs: dict[str, Any], trip: _Trip) -> Recommendation:
    mode, boost = prefs["commute_mode"], trip.boost
    if mode in ("bus", "metro_train"):
        return Recommendation(
            id="keep_public_transport", category=GETTING_AROUND, title="Keep using shared transport",
            action=(f"Keep using the {COMMUTE_MODES[mode].lower()} for {trip.text}. If you wait at a roadside stop, "
                    "stand back from the kerb and away from idling vehicles where you can."),
            reason=("Shared transport usually means lower emissions per passenger than a private vehicle, and the "
                    f"wait at the stop is where you are most exposed to roadside air{trip.departure_note}."),
            expected_direction_of_impact="Keeps your per-person transport emissions comparatively low.",
            effort="low", cost="low-cost",
            caveat="Per-person savings depend on how full the service is.",
            priority=3 + boost)
    if mode == "walk_cycle":
        return Recommendation(
            id="quieter_routes", category=GETTING_AROUND, title="Choose quieter routes",
            action=(f"For {trip.text}, use side streets, parks or paths away from heavy traffic wherever a safe "
                    "alternative exists."),
            reason=("Traffic exhaust is usually higher right beside busy roads, and walking or cycling means you "
                    "breathe harder along the way."),
            expected_direction_of_impact="May reduce how much traffic-related air you breathe on the way.",
            effort="low", cost="free",
            caveat=("Do not take an unsafe or much longer route; a route change will not remove regional "
                    "pollution."),
            priority=2 + boost)
    return Recommendation(
        id="plan_trips", category=GETTING_AROUND, title="Plan trips to avoid unnecessary travel",
        action=f"For {trip.text}, combine errands and skip trips that are not needed.",
        reason="Fewer trips means fewer vehicle emissions and less time spent in traffic.",
        expected_direction_of_impact="May reduce traffic emissions and your time in traffic.",
        effort="low", cost="free", caveat="Only as far as your routine allows.",
        priority=3 + boost)


def _transport_candidates(prefs: dict[str, Any], hourly: list | None, analysis: dict[str, Any]) -> list[Recommendation]:
    mode = prefs["commute_mode"]
    if mode == "wfh":
        return []  # nothing commute-related for people who do not commute
    trip = _trip_info(prefs, hourly, analysis)
    out = [_flex_departure(trip, analysis)] if trip.in_higher_window else []
    if mode in ("car", "motorcycle"):
        out += _vehicle_recommendations(prefs, trip)
    else:
        out.append(_other_mode_recommendation(prefs, trip))
    return out


_COMPARISON_CAVEAT = ("This compares forecast periods in a regional model; it does not mean any hour is safe. "
                      "Stop and rest if you feel unwell.")


def _outdoor_exercise_recommendation(prefs: dict[str, Any], hourly: list | None,
                                     analysis: dict[str, Any]) -> Recommendation:
    metric, label, boost = analysis["metric"], analysis["label"], _boost(prefs, "exercise")
    clear = analysis["clear_difference"]
    lower = analysis["lower"]["label"] if clear else None
    slot = EXERCISE_SLOTS.get(prefs["exercise_time"])
    slot_avg = _slot_avg(hourly, metric, *slot) if slot else None
    slot_name = prefs["exercise_time"]

    if not clear:
        return Recommendation(
            id="exercise_general", category=DAILY_ACTIVITIES, title="Keep outdoor exercise flexible",
            action=("The forecast does not show a clear lower period, so keep outdoor sessions lighter or shorter "
                    "when you can, pick parks or paths away from busy roads, and have an indoor option ready."),
            reason="No clear best time can be named from the data available.",
            expected_direction_of_impact="May reduce how much polluted air you breathe during exercise.",
            effort="low", cost="free",
            caveat="General guidance only; follow any local public-health advisory.",
            priority=3 + boost)
    if slot_avg is not None and not _is_clearly_above(analysis, slot_avg):
        return Recommendation(
            id="exercise_slot_ok", category=DAILY_ACTIVITIES,
            title="Your usual exercise time looks comparatively fine",
            action=(f"Your usual {slot_name} session is forecast around {describe(metric, slot_avg)}, close to the "
                    f"lowest waking-hours period ({lower}). Keep it, pick parks or paths away from busy roads, "
                    "and have an indoor backup."),
            reason="Within this model your usual slot is not clearly worse than the lower period.",
            expected_direction_of_impact="Keeps your outdoor exercise out of the relatively higher period.",
            effort="low", cost="free", caveat=_COMPARISON_CAVEAT,
            priority=2 + boost)
    if slot_avg is not None:
        action = (f"Your usual {slot_name} session is forecast around {describe(metric, slot_avg)}, versus "
                  f"{describe(metric, analysis['lower']['avg'])} in the relatively lower period ({lower}). "
                  "If you can, move it there, or switch to an indoor session on higher days.")
        reason = (f"The model shows your usual {slot_name} slot clearly above the lower period for {label}, "
                  "and harder exercise increases how much air you breathe.")
    else:
        action = (f"If you exercise outdoors, consider the relatively lower forecast period ({lower}), "
                  "or an indoor alternative on higher-forecast days.")
        reason = (f"The model forecasts a clear difference in {label} across today's waking hours (06:00–22:00), "
                  "and harder exercise increases how much air you breathe.")
    return Recommendation(
        id="shift_exercise", category=DAILY_ACTIVITIES, title="Plan outdoor exercise for the lower period",
        action=action, reason=reason,
        expected_direction_of_impact="May reduce time spent outdoors during a higher modelled period.",
        effort="medium", cost="free", caveat=_COMPARISON_CAVEAT,
        priority=1 + boost)


def _exercise_recommendation(prefs: dict[str, Any], hourly: list | None, analysis: dict[str, Any]) -> Recommendation:
    exercise = prefs["exercise"]
    if exercise == "outdoors":
        return _outdoor_exercise_recommendation(prefs, hourly, analysis)
    if exercise == "indoors":
        return Recommendation(
            id="indoor_exercise", category=DAILY_ACTIVITIES, title="Keep exercising indoors",
            action=("Your indoor routine already avoids exercising beside traffic; keep it and ventilate the room "
                    "when outdoor conditions look comparatively better."),
            reason=("Harder breathing during exercise increases how much air you take in, so the quality of that "
                    "air matters."),
            expected_direction_of_impact="Avoids outdoor exposure while exercising.",
            effort="low", cost="free",
            caveat="Indoor air can also hold pollution from cooking, smoking or incense; see the home tips.",
            priority=3 + _boost(prefs, "exercise"))
    if analysis["clear_difference"]:
        return Recommendation(
            id="shift_errands", category=DAILY_ACTIVITIES, title="Time outdoor errands for the lower period",
            action=("Where you can choose, do outdoor errands or walks during the relatively lower forecast period "
                    f"({analysis['lower']['label']})."),
            reason=(f"The model forecasts a clear difference in {analysis['label']} across today's waking hours "
                    "(06:00–22:00)."),
            expected_direction_of_impact="May reduce time spent outdoors during a higher modelled period.",
            effort="low", cost="free",
            caveat=("Only when your schedule is flexible; this is a forecast comparison, not a safety guarantee."),
            priority=2)
    return Recommendation(
        id="errands_general", category=DAILY_ACTIVITIES, title="Keep outdoor time purposeful",
        action="Group outdoor errands together and avoid lingering next to busy roads.",
        reason=("No clear lower period can be identified from the forecast, so conservative everyday habits are "
                "the safest guidance."),
        expected_direction_of_impact="May reduce unnecessary time near traffic.",
        effort="low", cost="free", caveat="General guidance only.", priority=4)


def _sensitive_household_recommendation(prefs: dict[str, Any], analysis: dict[str, Any]) -> Recommendation:
    groups = ", ".join(HOUSEHOLD_OPTIONS[k].lower() for k in prefs["household"])
    when = f" during the relatively lower period ({analysis['lower']['label']})" if analysis["clear_difference"] else ""
    return Recommendation(
        id="sensitive_household", category=DAILY_ACTIVITIES, title="Look after the more sensitive people at home",
        action=(f"Plan outdoor play, walks and school or errand trips{when} where you can, and keep a comfortable "
                "indoor activity ready for higher-forecast days."),
        reason=(f"You mentioned {groups} at home. Children, older adults and people who are more sensitive to air "
                "pollution are generally affected sooner by polluted air."),
        expected_direction_of_impact="May reduce their time outdoors during a higher modelled period.",
        effort="low", cost="free",
        caveat="General information, not medical advice. Follow your doctor's guidance for any health condition.",
        priority=2)


_CHECK_ADVISORY = Recommendation(
    id="check_advisory", category=DAILY_ACTIVITIES, title="Check local advisories",
    action="Look at your local public-health or pollution-control advisory before planning long outdoor activity.",
    reason="Official local advisories draw on monitoring this app does not have.",
    expected_direction_of_impact="Helps you act on locally verified information.",
    effort="low", cost="free", caveat="This app gives general information, not medical advice.",
    priority=6)


def _activity_candidates(prefs: dict[str, Any], hourly: list | None, analysis: dict[str, Any]) -> list[Recommendation]:
    out = [_exercise_recommendation(prefs, hourly, analysis)]
    if prefs["household"]:
        out.append(_sensitive_household_recommendation(prefs, analysis))
    out.append(_CHECK_ADVISORY)
    return out


_SOURCE_CONTROL_CAVEAT = "Does not change outdoor air; you cannot measure the effect with this app."
_SOURCE_STEPS = {
    "smoking": "take smoking outside, away from doors and windows",
    "incense": "use incense or dhoop less often, and only in a well-ventilated room",
    "candles": "swap candles for electric lights where you can",
    "waste_burning": ("do not burn waste or leaves; use municipal collection or composting and report burning "
                      "nearby to your local body"),
}


def _source_control(prefs: dict[str, Any]) -> Recommendation:
    chosen = prefs["indoor_sources"]
    if not chosen:
        return Recommendation(
            id="source_control", category=AT_HOME, title="Cut indoor pollution at the source",
            action=("Avoid indoor smoking, incense, candles and any waste burning; use a kitchen exhaust that vents "
                    "outdoors when you cook; damp-dust and damp-mop instead of dry sweeping."),
            reason=("Indoor sources add particles directly to the air you breathe at home, and they are the part a "
                    "household controls most easily."),
            expected_direction_of_impact=("Removes avoidable indoor pollution sources, which can lower indoor "
                                          "particle levels."),
            effort="low", cost="free", caveat=_SOURCE_CONTROL_CAVEAT, priority=1)
    mentioned = ", ".join(_SOURCE_SHORT[k] for k in chosen)
    steps = "; ".join(_SOURCE_STEPS[k] for k in chosen)
    return Recommendation(
        id="source_control", category=AT_HOME, title="Cut the indoor sources you mentioned",
        action=f"You mentioned {mentioned}: {steps}. Also damp-dust and damp-mop instead of dry sweeping.",
        reason=("These add particles directly to the air you breathe at home, and they are the part a household "
                "controls most easily."),
        expected_direction_of_impact="Removes avoidable pollution sources, which can lower indoor particle levels.",
        effort="low", cost="free", caveat=_SOURCE_CONTROL_CAVEAT, priority=1)


def _cooking_recommendation(prefs: dict[str, Any]) -> Recommendation | None:
    if prefs["cooking"] == "biomass":
        return Recommendation(
            id="cooking_smoke", category=AT_HOME, title="Reduce kitchen smoke",
            action=("Cook with a chimney or exhaust fan that vents outdoors, or next to an open window, and keep "
                    "children and older family members out of the cooking area. If a cleaner fuel such as LPG/PNG "
                    "or induction becomes available or affordable, it is the biggest long-term fix."),
            reason=("Cooking with solid fuel releases a lot of smoke into the home, and it is one of the largest "
                    "indoor particle sources."),
            expected_direction_of_impact="May substantially lower indoor smoke during cooking.",
            effort="medium", cost="low-cost",
            caveat=("Switching fuel depends on availability and cost; ventilating the kitchen helps but does not "
                    "remove the smoke."),
            priority=1)
    if prefs["cooking"] == "gas" or "cooking" in prefs["struggles"]:
        return Recommendation(
            id="cooking_smoke", category=AT_HOME, title="Vent the kitchen while you cook",
            action=("Switch on the exhaust fan or chimney (vented outdoors) or open a window while cooking, "
                    "especially when frying, and keep it running a few minutes afterwards."),
            reason="Cooking, particularly frying and high-heat cooking, adds fumes and particles to indoor air.",
            expected_direction_of_impact="May lower indoor fumes and particles after cooking.",
            effort="low", cost="free",
            caveat="Only helps if the exhaust actually vents outdoors; a recirculating hood does little for fumes.",
            priority=2 + _boost(prefs, "cooking"))
    return None


def _ventilation_recommendation(prefs: dict[str, Any], analysis: dict[str, Any]) -> Recommendation:
    boost = _boost(prefs, "indoor_air")
    clear = analysis["clear_difference"]
    extra = ""
    if clear and boost:
        extra = (f" Keep windows closed during the relatively higher period ({analysis['higher']['label']}) and "
                 "wipe sills and floors with a damp cloth to catch settled dust.")
    elif boost:
        extra = " Wipe window sills and floors with a damp cloth to catch settled dust."
    if clear:
        return Recommendation(
            id="ventilation", category=AT_HOME, title="Ventilate in the lower period",
            action=("If you need to air out rooms, open windows briefly during the relatively lower forecast period "
                    f"({analysis['lower']['label']}) rather than keeping everything shut all day." + extra),
            reason="Stale indoor air can build up from cooking and other indoor sources, so ventilation still matters.",
            expected_direction_of_impact=("May bring in air that is forecast to be comparatively cleaner than at "
                                          "other waking hours."),
            effort="low", cost="free",
            caveat=("Ventilate only when practical; heat, noise, a nearby road or smoke may argue against opening "
                    "windows."),
            priority=2 + boost)
    return Recommendation(
        id="ventilation", category=AT_HOME, title="Ventilate sensibly, not never",
        action=("Do not keep windows shut all day by default. Air out rooms briefly when conditions outside look "
                "comparatively better, or away from busy roads, and use the kitchen exhaust while cooking." + extra),
        reason=(f"The forecast shows no clear lower period for {analysis['label']}, and stale indoor air can build "
                "up from cooking and other indoor sources."),
        expected_direction_of_impact="May balance fresh air against bringing in outdoor pollution.",
        effort="low", cost="free",
        caveat="Ventilation decisions depend on heat, nearby sources and any filtration you have.",
        priority=2 + boost)


_WFH_WORKSPACE = Recommendation(
    id="wfh_workspace", category=AT_HOME, title="Set up your work-from-home space",
    action=("Keep your desk away from the kitchen and from windows facing a busy road, and, if you have a purifier, "
            "run it in the room where you work."),
    reason="Working from home means most of your day is spent in one room, so that room's air matters most.",
    expected_direction_of_impact="May lower the particle levels you breathe during work hours.",
    effort="low", cost="free",
    caveat="Depends on your layout; you cannot measure the effect with this app.",
    priority=1)


def _purifier_recommendation(purifier: str) -> Recommendation:
    if purifier == "yes":
        return Recommendation(
            id="maintain_purifier", category=AT_HOME, title="Use and maintain your air purifier",
            action=("Run it in the room you spend most time in (for example the bedroom at night, or your work "
                    "room), with doors and windows mostly closed while it runs, and replace or clean the filter on "
                    "schedule."),
            reason="A maintained particle filter can remove particles from the air in a room.",
            expected_direction_of_impact="May lower indoor particle levels in that room.",
            effort="low", cost="low-cost",
            caveat=("A purifier does not remove all gases, and a clogged filter or an undersized unit does "
                    "little."),
            priority=2)
    follow_up = ("Check whether yours has one and is sized for the room." if purifier == "unsure"
                 else "It is optional, not essential.")
    return Recommendation(
        id="consider_purifier", category=AT_HOME, title="Consider a correctly sized particle filter",
        action=("If affordable, a purifier with a particle (HEPA-type) filter sized for the room is a reasonable "
                f"addition. {follow_up}"),
        reason="Filtering removes particles that source control and ventilation do not.",
        expected_direction_of_impact="May lower indoor particle levels in the room where it runs.",
        effort="medium", cost="paid",
        caveat=("Costs money and electricity and needs filter changes. Houseplants and home hacks are not a "
                "reliable way to remove PM2.5."),
        priority=3)


def _home_candidates(prefs: dict[str, Any], analysis: dict[str, Any]) -> list[Recommendation]:
    out = [_source_control(prefs), _ventilation_recommendation(prefs, analysis),
           _purifier_recommendation(prefs["purifier"])]
    cooking = _cooking_recommendation(prefs)
    if cooking:
        out.append(cooking)
    if prefs["commute_mode"] == "wfh":
        out.append(_WFH_WORKSPACE)
    return out


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def build_recommendations(prefs: dict[str, Any], hourly: list | None) -> list[dict[str, str]]:
    """Return 3-5 recommendations, grouped in CATEGORIES order.

    Raises ValueError for invalid preferences. Missing or malformed forecast
    data simply yields general, conservative guidance.
    """
    prefs = validate_preferences(prefs)
    hourly = hourly or []
    analysis = analyze_forecast(hourly)
    candidates = (_transport_candidates(prefs, hourly, analysis)
                  + _home_candidates(prefs, analysis)
                  + _activity_candidates(prefs, hourly, analysis))
    candidates.sort(key=lambda c: (c.priority, c.id))

    chosen: list[Recommendation] = []
    for category in CATEGORIES:  # best candidate of each category first
        best = next((c for c in candidates if c.category == category), None)
        if best:
            chosen.append(best)
    for cand in candidates:      # then fill by priority
        if len(chosen) >= MAX_RECOMMENDATIONS:
            break
        if cand not in chosen:
            chosen.append(cand)
    chosen.sort(key=lambda c: (CATEGORIES.index(c.category), c.priority, c.id))
    return [rec.public() for rec in chosen]


def build_checklist(place_label: str, analysis: dict[str, Any], retrieved_at: str | None,
                    is_sample: bool = False) -> str:
    """Plain-text shareable checklist. General actions only: no coordinates, no household details."""
    label = analysis.get("label", "PM2.5")
    lines = ["BreatheWise household clean-air checklist", f"Area: {place_label}"]
    if is_sample:
        lines.append("NOTE: built from SAMPLE data - not live.")
    lines.append("")
    if analysis.get("clear_difference"):
        lines.append(f"Forecast (modelled {label}, next 24 h): relatively lower around {analysis['lower']['label']}; "
                     f"relatively higher around {analysis['higher']['label']}.")
    else:
        lines.append(f"Forecast (modelled {label}): no clear lower or higher period could be identified.")
    lines += [
        "",
        "[ ] No indoor smoking, incense, candles or waste burning",
        "[ ] Use a kitchen exhaust that vents outdoors while cooking",
        "[ ] Damp-dust and damp-mop instead of dry sweeping",
        "[ ] Air out rooms briefly when outdoor conditions look comparatively better",
        "[ ] Share rides, use public transport or combine errands where practical",
        "[ ] Plan outdoor exercise and errands for the relatively lower period, or choose an indoor option",
        "[ ] If you have a purifier, check its filter and size; houseplants are not a substitute",
        "[ ] Check your local public-health advisory",
        "",
        CHECKLIST_SOURCE,
        "General information only, not medical advice.",
    ]
    if retrieved_at:
        lines.append(f"Forecast retrieved: {retrieved_at}")
    return "\n".join(lines)
