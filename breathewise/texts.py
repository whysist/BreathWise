"""User-facing wording that appears in more than one place, kept here so it is written once."""

# Fragments reused by the longer notices below.
US_AQI_NOT_INDIA = ("The AQI shown is the US AQI scale calculated by the data provider, "
                    "not India's National AQI.")
NOT_A_SENSOR = ("not readings from a sensor near your home and not official CPCB station data")

GENERAL_LIMITATION = (
    f"These are modelled regional forecast estimates (about 45 km grid cells for much of the world), "
    f"{NOT_A_SENSOR}. {US_AQI_NOT_INDIA}"
)

MEDICAL_NOTE = ("This app provides general air-quality information, not medical advice. "
                "Follow local public-health advisories and seek professional care for urgent symptoms.")

MODEL_CAVEAT = ("**Modelled forecast estimate, not a sensor reading.** These values come from a global "
                "atmospheric model (CAMS) via Open-Meteo. For much of the world the model grid is roughly 45 km wide, "
                "so it describes a wide area, not your street or home. It is not an official CPCB reading "
                "and says nothing about indoor air.")

SHORT_CAVEAT = ("Modelled regional forecast covering roughly a 45 km area, not a sensor at your home. "
                "Shown as US AQI, not India's CPCB AQI. More under “Explore the forecast”.")

AQI_NOTE = ("**About the AQI:** the AQI index (air quality index) turns pollutant levels into one number. "
            "This one is the **US AQI**, calculated by the data provider from the modelled concentrations. "
            "It is **not India's National AQI (CPCB)**, which uses a different scale, so it can differ from the AQI "
            "you see in Indian apps and news. Scale: 0–50 Good · 51–100 Moderate · 101–150 Unhealthy for sensitive "
            "groups · 151–200 Unhealthy · 201–300 Very unhealthy · 301+ Hazardous.")

GLOSSARY = ("**PM2.5** and **PM10** are tiny airborne particles under 2.5 and 10 micrometres across. "
            "**Nitrogen dioxide (NO₂)** is a gas released mainly by traffic and combustion. "
            "**Ozone (O₃)** is a gas formed when sunlight reacts with other pollutants. "
            "μg/m³ means micrograms per cubic metre of air.")

CHECKLIST_SOURCE = (f"Source: Open-Meteo Air Quality API (CAMS model). These are modelled regional forecast "
                    f"estimates, {NOT_A_SENSOR} and not indoor measurements. {US_AQI_NOT_INDIA}")
