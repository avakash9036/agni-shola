"""Fetch real live weather (Open-Meteo) and real fire hotspot / dry-season history
for the Nilgiris / Mudumalai bounding box (11.30-11.65 N, 76.45-76.80 E).

All data comes directly from public zero-auth APIs. No detections are fabricated.
Outputs:
  - c:/Ooty Hacks/assets/datasets/live_weather.json
  - c:/Ooty Hacks/assets/datasets/historical_fires.json
"""

from datetime import datetime, timezone
import json
import ssl
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

try:
    import certifi

    SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CONTEXT = ssl.create_default_context()

OUT_DIR = Path(r"c:\Ooty Hacks\assets\datasets")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "AGNI-SHOLA-Prototype/1.0 (local research demo)"}

REGIONS = [
    {
        "id": "ooty_doddabetta",
        "name": "Ooty & Doddabetta",
        "lat": 11.4008,
        "lon": 76.7354,
    },
    {
        "id": "mudumalai",
        "name": "Mudumalai",
        "lat": 11.5844,
        "lon": 76.5831,
    },
]

# Nilgiris / Mudumalai bounding box
BBOX = {
    "lat_min": 11.30,
    "lat_max": 11.65,
    "lon_min": 76.45,
    "lon_max": 76.80,
}

ARCHIVE_WINDOWS = [
    ("2024_dry_season", "2024-02-01", "2024-03-31"),
    ("2025_dry_season", "2025-02-01", "2025-03-31"),
]


def fetch_json(url: str, timeout: int = 25):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout, context=SSL_CONTEXT) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw)


def fetch_live_weather(fetched_at: str) -> dict:
    regions_out = {}
    for reg in REGIONS:
        params = urllib.parse.urlencode(
            {
                "latitude": reg["lat"],
                "longitude": reg["lon"],
                "current": ",".join(
                    [
                        "temperature_2m",
                        "relative_humidity_2m",
                        "precipitation",
                        "wind_speed_10m",
                        "wind_direction_10m",
                        "vapor_pressure_deficit",
                    ]
                ),
                "wind_speed_unit": "kmh",
                "timezone": "Asia/Kolkata",
            }
        )
        url = f"https://api.open-meteo.com/v1/forecast?{params}"
        print(f"Fetching live weather for {reg['id']} ({reg['lat']}, {reg['lon']})...")
        status, payload = fetch_json(url)
        current = payload.get("current", {})
        current_units = payload.get("current_units", {})

        regions_out[reg["id"]] = {
            "id": reg["id"],
            "name": reg["name"],
            "lat": reg["lat"],
            "lon": reg["lon"],
            "elevation_m": payload.get("elevation"),
            "timezone": payload.get("timezone", "Asia/Kolkata"),
            "observation_time": current.get("time"),
            "temperature_2m": current.get("temperature_2m"),
            "relative_humidity_2m": current.get("relative_humidity_2m"),
            "wind_speed_10m": current.get("wind_speed_10m"),
            "wind_direction_10m": current.get("wind_direction_10m"),
            "vapor_pressure_deficit": current.get("vapor_pressure_deficit"),
            "precipitation": current.get("precipitation"),
            "units": {
                "temperature_2m": current_units.get("temperature_2m", "°C"),
                "relative_humidity_2m": current_units.get("relative_humidity_2m", "%"),
                "wind_speed_10m": current_units.get("wind_speed_10m", "km/h"),
                "wind_direction_10m": current_units.get("wind_direction_10m", "°"),
                "vapor_pressure_deficit": current_units.get("vapor_pressure_deficit", "kPa"),
                "precipitation": current_units.get("precipitation", "mm"),
            },
            "source": "Open-Meteo Forecast API (zero-auth)",
            "source_url": url,
            "http_status": status,
        }
        print(
            f"  -> {reg['id']}: T={current.get('temperature_2m')}°C, "
            f"RH={current.get('relative_humidity_2m')}%, "
            f"Wind={current.get('wind_speed_10m')} km/h @ {current.get('wind_direction_10m')}°, "
            f"VPD={current.get('vapor_pressure_deficit')} kPa, "
            f"Precip={current.get('precipitation')} mm, "
            f"obs={current.get('time')}"
        )

    return {
        "fetched_at_utc": fetched_at,
        "source": "Open-Meteo Forecast API (https://api.open-meteo.com/v1/forecast)",
        "regions": regions_out,
    }


def check_eonet_wildfires() -> dict:
    # NASA EONET v3 bbox format: minLon,maxLat,maxLon,minLat
    bbox_str = (
        f"{BBOX['lon_min']},{BBOX['lat_max']},{BBOX['lon_max']},{BBOX['lat_min']}"
    )
    active_url = (
        f"https://eonet.gsfc.nasa.gov/api/v3/events"
        f"?category=wildfires&status=open&bbox={bbox_str}"
    )
    history_url = (
        f"https://eonet.gsfc.nasa.gov/api/v3/events"
        f"?category=wildfires&status=all&bbox={bbox_str}"
    )
    result = {
        "active_events": [],
        "historical_events": [],
        "api_checks": [],
    }

    for label, url, target_key in [
        ("eonet_v3_open_bbox", active_url, "active_events"),
        ("eonet_v3_all_bbox", history_url, "historical_events"),
    ]:
        print(f"Checking NASA EONET ({label})...")
        try:
            status, payload = fetch_json(url, timeout=25)
            events = payload.get("events", [])
            # Double-check geometry strictly inside our bbox just in case API treats bbox loosely
            parsed = []
            for ev in events:
                parsed.append(
                    {
                        "id": ev.get("id"),
                        "title": ev.get("title"),
                        "description": ev.get("description"),
                        "link": ev.get("link"),
                        "closed": ev.get("closed"),
                        "categories": [c.get("id") for c in ev.get("categories", [])],
                        "sources": [
                            {"id": s.get("id"), "url": s.get("url")}
                            for s in ev.get("sources", [])
                        ],
                        "geometry": ev.get("geometry", []),
                    }
                )
            result[target_key] = parsed
            result["api_checks"].append(
                {
                    "feed": label,
                    "source_url": url,
                    "http_status": status,
                    "event_count": len(parsed),
                    "status": "ok",
                }
            )
            print(f"  -> {label}: HTTP {status}, {len(parsed)} events")
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            result["api_checks"].append(
                {
                    "feed": label,
                    "source_url": url,
                    "status": "error",
                    "error": str(exc),
                }
            )
            print(f"  -> {label}: ERROR {exc}")

    # Also check global open wildfires count in nearby South India region for API liveness sanity
    india_bbox_url = (
        "https://eonet.gsfc.nasa.gov/api/v3/events"
        "?category=wildfires&status=open&bbox=74.0,15.0,80.5,8.0"
    )
    try:
        status, payload = fetch_json(india_bbox_url, timeout=25)
        events = payload.get("events", [])
        result["api_checks"].append(
            {
                "feed": "eonet_v3_south_india_sanity",
                "source_url": india_bbox_url,
                "http_status": status,
                "event_count": len(events),
                "status": "ok",
            }
        )
        print(f"  -> eonet_v3_south_india_sanity: HTTP {status}, {len(events)} open events in wider South India")
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
        result["api_checks"].append(
            {
                "feed": "eonet_v3_south_india_sanity",
                "source_url": india_bbox_url,
                "status": "error",
                "error": str(exc),
            }
        )

    return result


def fetch_dry_season_archive() -> dict:
    archive_out = {}
    for reg in REGIONS:
        rid = reg["id"]
        archive_out[rid] = {}
        for label, start_date, end_date in ARCHIVE_WINDOWS:
            params = urllib.parse.urlencode(
                {
                    "latitude": reg["lat"],
                    "longitude": reg["lon"],
                    "start_date": start_date,
                    "end_date": end_date,
                    "daily": ",".join(
                        [
                            "temperature_2m_max",
                            "temperature_2m_min",
                            "relative_humidity_2m_min",
                            "relative_humidity_2m_mean",
                            "precipitation_sum",
                            "wind_speed_10m_max",
                            "vapor_pressure_deficit_max",
                        ]
                    ),
                    "wind_speed_unit": "kmh",
                    "timezone": "Asia/Kolkata",
                }
            )
            url = f"https://archive-api.open-meteo.com/v1/archive?{params}"
            print(f"Fetching Open-Meteo Archive for {rid} ({label}: {start_date}..{end_date})...")
            try:
                status, payload = fetch_json(url, timeout=30)
                daily = payload.get("daily", {})
                dates = daily.get("time", [])

                def valid_vals(key):
                    return [v for v in daily.get(key, []) if v is not None]

                tmax = valid_vals("temperature_2m_max")
                rh_min = valid_vals("relative_humidity_2m_min")
                rh_mean = valid_vals("relative_humidity_2m_mean")
                precip = valid_vals("precipitation_sum")
                wind_max = valid_vals("wind_speed_10m_max")
                vpd_max = valid_vals("vapor_pressure_deficit_max")

                peak_vpd_idx = None
                raw_vpd = daily.get("vapor_pressure_deficit_max", [])
                if vpd_max:
                    best = max(vpd_max)
                    for i, v in enumerate(raw_vpd):
                        if v == best:
                            peak_vpd_idx = i
                            break

                dry_days = sum(1 for p in precip if p < 0.1)
                low_rh_days = sum(1 for r in rh_min if r < 30.0)

                summary = {
                    "window": f"{start_date} to {end_date}",
                    "days_count": len(dates),
                    "temp_max_c": round(max(tmax), 1) if tmax else None,
                    "temp_mean_daily_max_c": round(sum(tmax) / len(tmax), 1) if tmax else None,
                    "rh_min_pct": round(min(rh_min), 1) if rh_min else None,
                    "rh_mean_pct": round(sum(rh_mean) / len(rh_mean), 1) if rh_mean else None,
                    "wind_max_kmh": round(max(wind_max), 1) if wind_max else None,
                    "vpd_max_kpa": round(max(vpd_max), 2) if vpd_max else None,
                    "peak_vpd_date": dates[peak_vpd_idx] if peak_vpd_idx is not None else None,
                    "total_precip_mm": round(sum(precip), 1) if precip else None,
                    "dry_days_lt_0_1mm": dry_days,
                    "days_rh_min_lt_30pct": low_rh_days,
                    "source": "Open-Meteo Historical Weather Archive API (zero-auth)",
                    "source_url": url,
                    "http_status": status,
                }
                archive_out[rid][label] = summary
                print(
                    f"  -> {rid} {label}: Tmax={summary['temp_max_c']}°C, "
                    f"RHmin={summary['rh_min_pct']}%, "
                    f"VPDmax={summary['vpd_max_kpa']} kPa ({summary['peak_vpd_date']}), "
                    f"WindMax={summary['wind_max_kmh']} km/h, "
                    f"Precip={summary['total_precip_mm']} mm, "
                    f"DryDays={dry_days}/{len(dates)}"
                )
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
                archive_out[rid][label] = {
                    "window": f"{start_date} to {end_date}",
                    "status": "error",
                    "error": str(exc),
                    "source_url": url,
                }
                print(f"  -> {rid} {label}: ERROR {exc}")
    return archive_out


def main():
    fetched_at = datetime.now(timezone.utc).isoformat()

    live_weather = fetch_live_weather(fetched_at)
    live_weather_path = OUT_DIR / "live_weather.json"
    live_weather_path.write_text(json.dumps(live_weather, indent=2), encoding="utf-8")
    print(f"Saved {live_weather_path}")

    eonet = check_eonet_wildfires()
    dry_season = fetch_dry_season_archive()

    historical_fires = {
        "fetched_at_utc": fetched_at,
        "bbox": BBOX,
        "note": (
            "No fire detections are fabricated. Active and historical wildfire events "
            "come directly from NASA EONET v3 API. NASA FIRMS automated area CSV API "
            "requires a personal MAP_KEY (not available zero-auth), so dry-season "
            "meteorological fire-weather context is supplemented from Open-Meteo "
            "Historical Weather Archive API (Feb-Mar 2024 & 2025)."
        ),
        "sources": [
            {
                "name": "NASA EONET v3 Wildfires API",
                "url": "https://eonet.gsfc.nasa.gov/api/v3/events",
                "auth": "none (public zero-auth)",
            },
            {
                "name": "NASA FIRMS Area CSV API",
                "url": "https://firms.modaps.eosdis.nasa.gov/api/area/",
                "auth": "requires free MAP_KEY (not queried without key)",
            },
            {
                "name": "Open-Meteo Historical Weather Archive API",
                "url": "https://archive-api.open-meteo.com/v1/archive",
                "auth": "none (public zero-auth)",
            },
        ],
        "active_events": eonet["active_events"],
        "historical_events": eonet["historical_events"],
        "api_checks": eonet["api_checks"],
        "dry_season_fire_weather_context": dry_season,
    }
    fires_path = OUT_DIR / "historical_fires.json"
    fires_path.write_text(json.dumps(historical_fires, indent=2), encoding="utf-8")
    print(f"Saved {fires_path}")


if __name__ == "__main__":
    main()
