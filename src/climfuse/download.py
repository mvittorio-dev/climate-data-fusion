"""Builders for downloading common open datasets (network access required; not used in tests)."""


def era5_request(variable, years, months, area, out="era5.nc", dataset="reanalysis-era5-single-levels"):
    """Copernicus CDS ERA5 request (requires a free CDS account and ~/.cdsapirc).
    area = [north, west, south, east]."""
    import cdsapi
    req = {"product_type": ["reanalysis"], "variable": [variable], "year": [str(y) for y in years],
           "month": [f"{m:02d}" for m in months], "day": [f"{d:02d}" for d in range(1, 32)],
           "time": [f"{h:02d}:00" for h in range(24)], "area": area,
           "data_format": "netcdf"}
    cdsapi.Client().retrieve(dataset, req, out)
    return out


def chirps_daily_url(year, res="p05"):
    """CHIRPS v2.0 daily precipitation (global 50°S–50°N), one NetCDF per year."""
    return f"https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_daily/netcdf/{res}/chirps-v2.0.{year}.days_{res}.nc"


def ghcnd_station_url(station_id):
    """NOAA GHCN-Daily station CSV (e.g. 'USW00014758' = New Haven Tweed Airport)."""
    return f"https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access/{station_id}.csv"


def open_any(path):
    """Open NetCDF/GRIB with xarray and standardise coordinate names to (time, lat, lon)."""
    import xarray as xr
    ds = xr.open_dataset(path)
    ren = {k: v for k, v in {"latitude": "lat", "longitude": "lon", "valid_time": "time"}.items() if k in ds.dims or k in ds.coords}
    ds = ds.rename(ren).sortby("lat").sortby("lon")
    return ds
