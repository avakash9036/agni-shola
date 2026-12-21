import io
import json
import math
import urllib.request
from pathlib import Path
from PIL import Image
import numpy as np

OUT_DIR = Path(r"c:\Ooty Hacks\assets\datasets")
OUT_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "AGNI-SHOLA-Prototype/1.0 (local research demo)"}

REGIONS = [
    {
        "id": "ooty_doddabetta",
        "name": "Ooty & Doddabetta",
        "subtitle": "Ooty Town, Lake, Botanical Garden & Doddabetta Peak (2,637 m)",
        "bounds": {"lat_min": 11.350, "lat_max": 11.465, "lon_min": 76.660, "lon_max": 76.775},
        "zoom": 13,
        "landmarks": [
            {"name": "Doddabetta Peak", "lat": 11.4008, "lon": 76.7354, "note": "2,637 m highest peak in Nilgiris"},
            {"name": "Ooty Lake", "lat": 11.4064, "lon": 76.6889, "note": "Water body / west Ooty"},
            {"name": "Botanical Garden", "lat": 11.4184, "lon": 76.7109, "note": "Central Ooty"},
            {"name": "Charring Cross", "lat": 11.4114, "lon": 76.7069, "note": "Town center junction"},
            {"name": "Lovedale", "lat": 11.3778, "lon": 76.7114, "note": "South Ooty / valley"},
            {"name": "Snowdon", "lat": 11.4307, "lon": 76.7204, "note": "Northern ridge"},
            {"name": "Elk Hill", "lat": 11.3976, "lon": 76.7098, "note": "Hilltop / SE Ooty"},
            {"name": "Thalaiyatimund", "lat": 11.4250, "lon": 76.6800, "note": "NW plateau"},
        ],
    },
    {
        "id": "mudumalai",
        "name": "Mudumalai",
        "subtitle": "Theppakadu, Masinagudi, Moyar Gorge & Bandipur Border",
        "bounds": {"lat_min": 11.520, "lat_max": 11.635, "lon_min": 76.535, "lon_max": 76.650},
        "zoom": 13,
        "landmarks": [
            {"name": "Theppakadu", "lat": 11.5844, "lon": 76.5831, "note": "Reserve HQ & elephant camp"},
            {"name": "Masinagudi", "lat": 11.5724, "lon": 76.6435, "note": "Eastern gateway town"},
            {"name": "Kargudi", "lat": 11.5764, "lon": 76.5570, "note": "Forest checkpost"},
            {"name": "Moyar River", "lat": 11.6080, "lon": 76.6150, "note": "Northern river gorge"},
            {"name": "Bandipur Border", "lat": 11.6220, "lon": 76.5880, "note": "TN–KA forest corridor"},
            {"name": "Bokkapuram", "lat": 11.5470, "lon": 76.6330, "note": "Southern buffer zone"},
        ],
    },
]


def deg2num(lat_deg: float, lon_deg: float, zoom: int):
    lat_rad = math.radians(lat_deg)
    n = 2.0 ** zoom
    xtile = (lon_deg + 180.0) / 360.0 * n
    ytile = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return xtile, ytile


def fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read()


def stitch_layer(region, url_fn, mode="RGB"):
    z = region["zoom"]
    b = region["bounds"]
    x0f, y0f = deg2num(b["lat_max"], b["lon_min"], z)
    x1f, y1f = deg2num(b["lat_min"], b["lon_max"], z)
    x0, y0 = math.floor(x0f), math.floor(y0f)
    x1, y1 = math.floor(x1f), math.floor(y1f)

    tw = 256
    canvas = Image.new(mode, ((x1 - x0 + 1) * tw, (y1 - y0 + 1) * tw))
    for ty in range(y0, y1 + 1):
        for tx in range(x0, x1 + 1):
            url = url_fn(z, tx, ty)
            data = fetch_bytes(url)
            tile = Image.open(io.BytesIO(data)).convert(mode)
            canvas.paste(tile, ((tx - x0) * tw, (ty - y0) * tw))

    # Crop precisely to requested bounds
    left = round((x0f - x0) * tw)
    top = round((y0f - y0) * tw)
    right = round((x1f - x0) * tw)
    bottom = round((y1f - y0) * tw)
    return canvas.crop((left, top, right, bottom))


def main():
    meta_out = {"regions": []}
    for reg in REGIONS:
        rid = reg["id"]
        b = reg["bounds"]
        print(f"Fetching real tiles for {reg['name']}...")

        # 1. ESRI World Imagery (Satellite)
        sat_img = stitch_layer(
            reg,
            lambda z, x, y: f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            mode="RGB",
        ).resize((1024, 1024), Image.Resampling.LANCZOS)
        sat_path = OUT_DIR / f"{rid}_sat.jpg"
        sat_img.save(sat_path, quality=88)

        # 2. OpenStreetMap Street/Place Map
        osm_img = stitch_layer(
            reg,
            lambda z, x, y: f"https://tile.openstreetmap.org/{z}/{x}/{y}.png",
            mode="RGB",
        ).resize((1024, 1024), Image.Resampling.LANCZOS)
        osm_path = OUT_DIR / f"{rid}_osm.png"
        osm_img.save(osm_path, optimize=True)

        # 3. AWS Terrarium Real Elevation DEM (meters ASL)
        dem_img = stitch_layer(
            reg,
            lambda z, x, y: f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png",
            mode="RGB",
        ).resize((256, 256), Image.Resampling.BILINEAR)
        arr = np.asarray(dem_img, dtype=np.float32)
        elev_m = (arr[:, :, 0] * 256.0 + arr[:, :, 1] + arr[:, :, 2] / 256.0) - 32768.0
        elev_min = float(np.min(elev_m))
        elev_max = float(np.max(elev_m))
        print(f"  -> {rid}: elevation {elev_min:.1f} m to {elev_max:.1f} m ASL")

        # Save rounded integer elevation grid (compact JSON for hover readout)
        elev_path = OUT_DIR / f"{rid}_elev.json"
        elev_path.write_text(
            json.dumps(
                {
                    "w": 256,
                    "h": 256,
                    "min_m": round(elev_min, 1),
                    "max_m": round(elev_max, 1),
                    "data": np.round(elev_m).astype(int).flatten().tolist(),
                }
            ),
            encoding="utf-8",
        )

        # Project landmarks onto 256x256 grid
        landmarks_proj = []
        for lm in reg["landmarks"]:
            gx = (lm["lon"] - b["lon_min"]) / (b["lon_max"] - b["lon_min"]) * 255.0
            gy = (b["lat_max"] - lm["lat"]) / (b["lat_max"] - b["lat_min"]) * 255.0
            ix = max(0, min(255, round(gx)))
            iy = max(0, min(255, round(gy)))
            landmarks_proj.append(
                {
                    **lm,
                    "x": round(gx, 1),
                    "y": round(gy, 1),
                    "elev_m": round(float(elev_m[iy, ix]), 0),
                }
            )

        meta_out["regions"].append(
            {
                "id": rid,
                "name": reg["name"],
                "subtitle": reg["subtitle"],
                "bounds": b,
                "sat_url": f"/maps/{rid}_sat.jpg",
                "osm_url": f"/maps/{rid}_osm.png",
                "elev_url": f"/maps/{rid}_elev.json",
                "elev_min_m": round(elev_min, 1),
                "elev_max_m": round(elev_max, 1),
                "landmarks": landmarks_proj,
            }
        )

    meta_path = OUT_DIR / "real_maps_meta.json"
    meta_path.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"Saved metadata to {meta_path}")


if __name__ == "__main__":
    main()
