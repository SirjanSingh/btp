# Imagery provenance and licence (Jaipur tiles)

Written 2 Dec 2026. Short version for anyone who needs to cite or reuse the Jaipur imagery.

## Answer

The 16 Jaipur tiles (`map67_<col>-<row>.tif`) are **Google Satellite imagery**, downloaded with
**SAS.Planet (build 250505)** at zoom 19 on **14 to 15 April 2026**, then mosaicked and exported
in **QGIS**. They did not come through the Google Maps Platform API.

This was recovered from file timestamps and SAS.Planet's own config on the laptop. Nothing in the repo
recorded it before, and the GeoTIFFs carry no software or creator tag (only CRS, pixel scale and origin).

## Evidence

| When (2026) | What |
|---|---|
| 13 Apr | First mosaic exports `projs.tif`, `jp1.tif`, `btp.tif` on `G:` |
| 14 Apr, 03:14 | `mp_fin2.tif`, followed by `mp_fin4.tif` and `mp_final.tif` |
| 14 Apr, 15:31 | QGIS project `G:\projs\btp\bt.qgz` and `.aux.xml` files |
| 14 Apr, 16:47 | SAS.Planet cache `cache_sqlite\sat` gets z10 to z23 folders (628 MB total) |
| 15 Apr, 00:50 to 00:57 | The 16 `map67_*.tif` tiles written to `G:\projs\btp`, about 30 s apart |
| 15 Apr, about 01:08 | SAS.Planet settings saved (`SASPlanet.ini`, `LastSelection.hlg`) |

How the provider was identified:

- SAS.Planet install: `G:\amzn\SASPlanet_250505_[sasplanet.geojamal.com]\...`
- `SASPlanet.ini` has `[Maps] Map={F6574B06-E632-4D5F-BC75-C8FA658B57DF}`.
- That GUID is defined in `Maps\Google\GoogleSat.zmp\params.txt`, the only map definition whose
  cache name (`NameInCache`) is `sat`.
- The `sat` cache folder holds z10 to z23 tiles written on 14 Apr, which matches the z19 mosaic.
- Zoom 19 in Web Mercator is 0.2985821 m/px (Mercator metres). Multiply by cos(26.958 deg) for the true
  ground sample distance of about 0.2661 m/px at Jaipur. See `.planning/MASTER_CONTEXT.md`.

What the evidence does **not** show: the exact capture date of the underlying Google imagery (it is
whatever Google served on 14 to 15 April 2026, possibly a mix of dates per tile), and what the `map67`
name stands for.

## Licence position

**Unresolved. Do not treat this imagery as cleared for training or redistribution.**

- Google Maps Platform terms are reported to prohibit using Maps content to train, test, validate or
  fine-tune ML models, to prohibit bulk downloading or scraping of tiles for use outside the Services,
  and to list tracing or digitising features from satellite imagery as prohibited derived content.
  The Map Tiles API policy says the API is for visualisation and not for image analysis or object
  detection.
- **Verification status:** these points come from search-result fragments and one third-party summary,
  not from a full read of Google's current primary text. Re-read the current Google Maps Platform
  Service Specific Terms and the Google Maps/Google Earth Additional Terms before quoting any of this
  in a submitted document. No academic or research exception was found.
- Using SAS.Planet means the tiles were fetched through a third-party downloader, not the official API.
  That may raise an extra issue on top of the ML-training clause.
- Asking Google for written permission is possible but unlikely to succeed. If tried, go through LNMIIT,
  and do not depend on it for the timeline.

Sources checked:

- Map Tiles API Policies: https://developers.google.com/maps/documentation/tile/policies
- Maps Platform Service Specific Terms: https://cloud.google.com/maps-platform/terms/maps-service-terms
- Secondary summary (not primary, unverified): https://conductatlas.com/platform/google-maps/google-maps-platform-terms-of-service/no-scraping-or-content-extraction/

Label sources are fine and unrelated to this problem: Microsoft GlobalMLBuildingFootprints is ODbL v1.0
(share-alike) and Google Open Buildings v3 is CC BY 4.0 or ODbL v1.0. See `plan/07-risks-licensing-ethics.md`.

## What to do

1. **Report.** Include an "imagery provenance and licence" paragraph, for example: *Imagery: Google
   Satellite tiles, zoom 19, downloaded via SAS.Planet 250505 on 14 to 15 April 2026, used for a
   non-commercial academic BTP only.*
2. **Do not publish** the tiles or any derived masks or datasets. The repo is public, so check that no
   imagery or derived masks are committed.
3. **Frame it honestly.** Treat the Google imagery as development data and say that publication would
   need licensed imagery.
4. **Replacement candidates** (verify each licence before relying on it): ISRO Bhuvan / Cartosat,
   OpenAerialMap, Esri World Imagery, or LNMIIT drone capture. The pipeline reads GSD from the raster
   and is source-agnostic, so swapping imagery later costs a re-run, not a redesign.
5. **Permission** from Google, if wanted, via LNMIIT. Long shot.

## Related

- `plan/07-risks-licensing-ethics.md`: licensing options and the technical risk register
- `docs/sessions/2026-08-04-jaipur-domain-adaptation-plan.md`: where the licensing issue was first raised
- `.planning/MASTER_CONTEXT.md`: dataset facts (tiles, GSD, area) and the licence table
