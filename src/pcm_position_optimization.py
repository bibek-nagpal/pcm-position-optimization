# -*- coding: utf-8 -*-

import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# OUTPUT FOLDER
# ============================================================
OUT_DIR = Path("results/generated/pcm_full_study_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# EMBEDDED PILANI WEATHER DATA
# 4 consecutive days: 2025-05-10 to 2025-05-13
# 97 hourly endpoints => 96 hourly intervals
# ============================================================
WEATHER_ROWS = [
    ("2025-05-10T01:00:00+05:30", 28, 0,   0,   0),
    ("2025-05-10T02:00:00+05:30", 27, 0,   0,   0),
    ("2025-05-10T03:00:00+05:30", 26, 0,   0,   0),
    ("2025-05-10T04:00:00+05:30", 26, 0,   0,   0),
    ("2025-05-10T05:00:00+05:30", 26, 0,   0,   0),
    ("2025-05-10T06:00:00+05:30", 26, 0,   0,   0),
    ("2025-05-10T07:00:00+05:30", 27, 16,  0,   16),
    ("2025-05-10T08:00:00+05:30", 28, 122, 4,   124),
    ("2025-05-10T09:00:00+05:30", 29, 227, 167, 312),
    ("2025-05-10T10:00:00+05:30", 29, 271, 376, 523),
    ("2025-05-10T11:00:00+05:30", 31, 324, 443, 687),
    ("2025-05-10T12:00:00+05:30", 34, 358, 483, 804),
    ("2025-05-10T13:00:00+05:30", 35, 487, 288, 767),
    ("2025-05-10T14:00:00+05:30", 35, 562, 129, 687),
    ("2025-05-10T15:00:00+05:30", 36, 519, 33,  550),
    ("2025-05-10T16:00:00+05:30", 35, 424, 0,   424),
    ("2025-05-10T17:00:00+05:30", 34, 290, 0,   290),
    ("2025-05-10T18:00:00+05:30", 34, 111, 0,   111),
    ("2025-05-10T19:00:00+05:30", 35, 55,  0,   55),
    ("2025-05-10T20:00:00+05:30", 34, 8,   0,   8),
    ("2025-05-10T21:00:00+05:30", 32, 0,   0,   0),
    ("2025-05-10T22:00:00+05:30", 32, 0,   0,   0),
    ("2025-05-10T23:00:00+05:30", 31, 0,   0,   0),
    ("2025-05-11T00:00:00+05:30", 30, 0,   0,   0),
    ("2025-05-11T01:00:00+05:30", 29, 0,   0,   0),
    ("2025-05-11T02:00:00+05:30", 28, 0,   0,   0),
    ("2025-05-11T03:00:00+05:30", 27, 0,   0,   0),
    ("2025-05-11T04:00:00+05:30", 26, 0,   0,   0),
    ("2025-05-11T05:00:00+05:30", 25, 0,   0,   0),
    ("2025-05-11T06:00:00+05:30", 26, 0,   0,   0),
    ("2025-05-11T07:00:00+05:30", 26, 16,  0,   16),
    ("2025-05-11T08:00:00+05:30", 28, 103, 0,   103),
    ("2025-05-11T09:00:00+05:30", 30, 226, 81,  269),
    ("2025-05-11T10:00:00+05:30", 31, 309, 236, 468),
    ("2025-05-11T11:00:00+05:30", 33, 376, 314, 635),
    ("2025-05-11T12:00:00+05:30", 36, 409, 389, 769),
    ("2025-05-11T13:00:00+05:30", 37, 370, 530, 887),
    ("2025-05-11T14:00:00+05:30", 38, 379, 512, 874),
    ("2025-05-11T15:00:00+05:30", 40, 364, 482, 802),
    ("2025-05-11T16:00:00+05:30", 39, 302, 492, 691),
    ("2025-05-11T17:00:00+05:30", 39, 263, 378, 503),
    ("2025-05-11T18:00:00+05:30", 39, 192, 212, 291),
    ("2025-05-11T19:00:00+05:30", 39, 71,  0,   71),
    ("2025-05-11T20:00:00+05:30", 37, 4,   0,   4),
    ("2025-05-11T21:00:00+05:30", 33, 0,   0,   0),
    ("2025-05-11T22:00:00+05:30", 31, 0,   0,   0),
    ("2025-05-11T23:00:00+05:30", 29, 0,   0,   0),
    ("2025-05-12T00:00:00+05:30", 28, 0,   0,   0),
    ("2025-05-12T01:00:00+05:30", 29, 0,   0,   0),
    ("2025-05-12T02:00:00+05:30", 29, 0,   0,   0),
    ("2025-05-12T03:00:00+05:30", 28, 0,   0,   0),
    ("2025-05-12T04:00:00+05:30", 26, 0,   0,   0),
    ("2025-05-12T05:00:00+05:30", 25, 0,   0,   0),
    ("2025-05-12T06:00:00+05:30", 25, 0,   0,   0),
    ("2025-05-12T07:00:00+05:30", 26, 21,  4,   21),
    ("2025-05-12T08:00:00+05:30", 28, 112, 143, 155),
    ("2025-05-12T09:00:00+05:30", 29, 198, 311, 351),
    ("2025-05-12T10:00:00+05:30", 31, 263, 431, 553),
    ("2025-05-12T11:00:00+05:30", 33, 305, 511, 726),
    ("2025-05-12T12:00:00+05:30", 36, 328, 562, 849),
    ("2025-05-12T13:00:00+05:30", 36, 337, 587, 910),
    ("2025-05-12T14:00:00+05:30", 38, 336, 585, 903),
    ("2025-05-12T15:00:00+05:30", 40, 319, 566, 832),
    ("2025-05-12T16:00:00+05:30", 40, 267, 567, 717),
    ("2025-05-12T17:00:00+05:30", 40, 289, 308, 489),
    ("2025-05-12T18:00:00+05:30", 40, 226, 20,  236),
    ("2025-05-12T19:00:00+05:30", 39, 36,  0,   36),
    ("2025-05-12T20:00:00+05:30", 36, 7,   0,   7),
    ("2025-05-12T21:00:00+05:30", 33, 0,   0,   0),
    ("2025-05-12T22:00:00+05:30", 32, 0,   0,   0),
    ("2025-05-12T23:00:00+05:30", 32, 0,   0,   0),
    ("2025-05-13T00:00:00+05:30", 31, 0,   0,   0),
    ("2025-05-13T01:00:00+05:30", 30, 0,   0,   0),
    ("2025-05-13T02:00:00+05:30", 29, 0,   0,   0),
    ("2025-05-13T03:00:00+05:30", 29, 0,   0,   0),
    ("2025-05-13T04:00:00+05:30", 30, 0,   0,   0),
    ("2025-05-13T05:00:00+05:30", 30, 20,  2,   21),
    ("2025-05-13T06:00:00+05:30", 31, 118, 95,  147),
    ("2025-05-13T07:00:00+05:30", 31, 214, 265, 345),
    ("2025-05-13T08:00:00+05:30", 32, 288, 378, 544),
    ("2025-05-13T09:00:00+05:30", 32, 325, 484, 724),
    ("2025-05-13T10:00:00+05:30", 33, 339, 555, 854),
    ("2025-05-13T11:00:00+05:30", 34, 342, 589, 917),
    ("2025-05-13T12:00:00+05:30", 37, 333, 596, 911),
    ("2025-05-13T13:00:00+05:30", 38, 317, 572, 837),
    ("2025-05-13T14:00:00+05:30", 40, 315, 453, 678),
    ("2025-05-13T15:00:00+05:30", 41, 347, 112, 422),
    ("2025-05-13T16:00:00+05:30", 40, 160, 0,   160),
    ("2025-05-13T17:00:00+05:30", 38, 55,  0,   55),
    ("2025-05-13T18:00:00+05:30", 37, 5,   0,   5),
    ("2025-05-13T19:00:00+05:30", 36, 0,   0,   0),
    ("2025-05-13T20:00:00+05:30", 35, 0,   0,   0),
    ("2025-05-13T21:00:00+05:30", 33, 0,   0,   0),
    ("2025-05-13T22:00:00+05:30", 32, 0,   0,   0),
    ("2025-05-13T23:00:00+05:30", 31, 0,   0,   0),
    ("2025-05-14T00:00:00+05:30", 30, 0,   0,   0),
    ("2025-05-14T01:00:00+05:30", 29, 0,   0,   0),
]


# ============================================================
# LOCATION / SOLAR SETTINGS
# ============================================================
LATITUDE_DEG = 28.380210
LONGITUDE_DEG = 75.609170
UTC_OFFSET_HOURS = 5.5
WALL_AZIMUTH_DEG = 270.0
SURFACE_TILT_DEG = 90.0
GROUND_ALBEDO = 0.2


# ============================================================
# NUMERICAL SETTINGS
# ============================================================
DX = 0.0005
DT = 20.0
STEPS_PER_HOUR = int(round(3600 / DT))
LAST_DAY_HOURS = 24
LAST_DAY_STEPS = LAST_DAY_HOURS * STEPS_PER_HOUR


# ============================================================
# WALL / MATERIAL PROPERTIES
# ============================================================
GYPSUM_THICKNESS = 0.0127
INSULATION_THICKNESS_BASE = 0.0890
OSB_THICKNESS = 0.0205

MAT_GYPSUM = {"rho": 800.0, "cp": 1090.0, "k": 0.16}
MAT_INS = {"rho": 12.7, "cp": 840.0, "k": 0.045}
MAT_OSB = {"rho": 650.0, "cp": 1210.0, "k": 0.13}

H_IN = 8.7
H_OUT = 23.0
ALPHA_SOLAR = 0.6

BASE_PCM_THICKNESS_M = 0.005
BASE_PCM_LATENT_JKG = 179000.0
BASE_PCM_K = 0.20
BASE_PCM_RHO = 0.5 * (880.0 + 760.0)
BASE_PCM_CP_SOLID = 2000.0
BASE_PCM_CP_LIQ = 2000.0
BASE_PCM_T_MELT_START = 26.0
BASE_PCM_T_MELT_END = 28.0
BASE_T_INDOOR_C = 26.0

THICKNESS_CASES_MM = [1, 2, 5, 7]
MELTING_RANGE_CASES = [(24.0, 26.0), (26.0, 28.0), (28.0, 30.0)]
HEAT_OF_FUSION_CASES_KJKG = [80.0, 179.0, 320.0]
INDOOR_T_CASES_C = [22.0, 24.0, 26.0]


# ============================================================
# WEATHER / SOLAR HELPERS
# ============================================================
def equation_of_time_minutes(n):
    B = 2.0 * math.pi * (n - 81) / 364.0
    return 9.87 * math.sin(2 * B) - 7.53 * math.cos(B) - 1.5 * math.sin(B)


def solar_declination_rad(n):
    return math.radians(23.45) * math.sin(2.0 * math.pi * (284 + n) / 365.0)


def solar_position(ts, lat_deg, lon_deg, utc_offset_hours):
    n = ts.dayofyear
    phi = math.radians(lat_deg)
    decl = solar_declination_rad(n)
    eot = equation_of_time_minutes(n)

    local_standard_meridian = 15.0 * utc_offset_hours
    local_time = ts.hour + ts.minute / 60.0 + ts.second / 3600.0

    time_correction_min = 4.0 * (lon_deg - local_standard_meridian) + eot
    solar_time = local_time + time_correction_min / 60.0

    hour_angle_deg = 15.0 * (solar_time - 12.0)
    omega = math.radians(hour_angle_deg)

    cos_zen = (
        math.sin(phi) * math.sin(decl)
        + math.cos(phi) * math.cos(decl) * math.cos(omega)
    )
    cos_zen = max(min(cos_zen, 1.0), -1.0)
    zen_deg = math.degrees(math.acos(cos_zen))

    sin_az = -math.cos(decl) * math.sin(omega) / max(math.sin(math.radians(zen_deg)), 1e-9)
    cos_az = (
        (math.sin(decl) - math.sin(phi) * math.cos(math.radians(zen_deg)))
        / (math.cos(phi) * max(math.sin(math.radians(zen_deg)), 1e-9))
    )
    az_deg = math.degrees(math.atan2(sin_az, cos_az))
    az_deg = (az_deg + 360.0) % 360.0

    return zen_deg, az_deg


def irradiance_on_tilted_surface(ghi, dni, dhi, ts, lat_deg, lon_deg,
                                 utc_offset_hours, surface_tilt_deg,
                                 surface_azimuth_deg, albedo=0.2):
    zen_deg, az_sun_deg = solar_position(ts, lat_deg, lon_deg, utc_offset_hours)

    if zen_deg >= 90.0:
        return 0.0, zen_deg, az_sun_deg

    beta = math.radians(surface_tilt_deg)
    gamma = math.radians(surface_azimuth_deg)
    zen = math.radians(zen_deg)
    az = math.radians(az_sun_deg)

    cos_inc = (
        math.cos(zen) * math.cos(beta)
        + math.sin(zen) * math.sin(beta) * math.cos(az - gamma)
    )
    cos_inc = max(cos_inc, 0.0)

    beam = dni * cos_inc
    diffuse = dhi * (1.0 + math.cos(beta)) / 2.0
    reflected = ghi * albedo * (1.0 - math.cos(beta)) / 2.0

    return max(beam + diffuse + reflected, 0.0), zen_deg, az_sun_deg


def piecewise_linear(values_hourly, dt_seconds):
    n_intervals = len(values_hourly) - 1
    steps_per_hour = int(round(3600 / dt_seconds))
    total_steps = n_intervals * steps_per_hour
    out = np.zeros(total_steps, dtype=float)

    for h in range(n_intervals):
        v0 = values_hourly[h]
        v1 = values_hourly[h + 1]
        for s in range(steps_per_hour):
            f = s / steps_per_hour
            out[h * steps_per_hour + s] = v0 + f * (v1 - v0)
    return out


def build_weather_df():
    weather = pd.DataFrame(
        WEATHER_ROWS,
        columns=["period_end", "air_temp_C", "DHI_Wm2", "DNI_Wm2", "GHI_Wm2"]
    )
    weather["period_end"] = pd.to_datetime(weather["period_end"])

    I_wall = []
    zenith = []
    azimuth = []

    for _, row in weather.iterrows():
        I, z, a = irradiance_on_tilted_surface(
            ghi=float(row["GHI_Wm2"]),
            dni=float(row["DNI_Wm2"]),
            dhi=float(row["DHI_Wm2"]),
            ts=row["period_end"],
            lat_deg=LATITUDE_DEG,
            lon_deg=LONGITUDE_DEG,
            utc_offset_hours=UTC_OFFSET_HOURS,
            surface_tilt_deg=SURFACE_TILT_DEG,
            surface_azimuth_deg=WALL_AZIMUTH_DEG,
            albedo=GROUND_ALBEDO,
        )
        I_wall.append(I)
        zenith.append(z)
        azimuth.append(a)

    weather["solar_zenith_deg"] = zenith
    weather["solar_azimuth_deg"] = azimuth
    weather["I_west_wall_Wm2"] = I_wall
    weather["T_outer_effective_C"] = (
        weather["air_temp_C"] + ALPHA_SOLAR * weather["I_west_wall_Wm2"] / H_OUT
    )

    weather.to_csv(OUT_DIR / "boundary_conditions_4day.csv", index=False)
    return weather


# ============================================================
# PCM / WALL HELPERS
# ============================================================
def pcm_cp_effective(temp_c, cp_solid, cp_liq, latent_jkg, t_melt_start, t_melt_end):
    cp = np.full_like(temp_c, cp_solid, dtype=float)
    latent_term = latent_jkg / (t_melt_end - t_melt_start)

    mush = (temp_c >= t_melt_start) & (temp_c <= t_melt_end)
    liquid = temp_c > t_melt_end

    cp[mush] = cp_solid + latent_term
    cp[liquid] = cp_liq
    return cp


def tdma(a, b, c, d):
    n = len(b)
    cp = np.zeros(n - 1)
    dp = np.zeros(n)

    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]

    for i in range(1, n - 1):
        denom = b[i] - a[i - 1] * cp[i - 1]
        cp[i] = c[i] / denom
        dp[i] = (d[i] - a[i - 1] * dp[i - 1]) / denom

    dp[-1] = (d[-1] - a[-1] * dp[-2]) / (b[-1] - a[-1] * cp[-2])

    x = np.zeros(n)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def build_wall_no_pcm(dx):
    layers = [
        (GYPSUM_THICKNESS, MAT_GYPSUM["rho"], MAT_GYPSUM["cp"], MAT_GYPSUM["k"], False),
        (INSULATION_THICKNESS_BASE, MAT_INS["rho"], MAT_INS["cp"], MAT_INS["k"], False),
        (OSB_THICKNESS, MAT_OSB["rho"], MAT_OSB["cp"], MAT_OSB["k"], False),
    ]

    x, rho, cp, k, pcm_mask = [], [], [], [], []
    x0 = 0.0
    for thick, r, c, kk, is_pcm in layers:
        n = int(round(thick / dx))
        for i in range(n):
            x.append(x0 + (i + 0.5) * dx)
            rho.append(r)
            cp.append(c)
            k.append(kk)
            pcm_mask.append(is_pcm)
        x0 += n * dx

    return {
        "x": np.array(x, dtype=float),
        "rho": np.array(rho, dtype=float),
        "cp_base": np.array(cp, dtype=float),
        "k": np.array(k, dtype=float),
        "pcm_mask": np.array(pcm_mask, dtype=bool),
    }


def build_wall_with_pcm(dx, pcm_location_index, pcm_thickness_m, pcm_rho,
                        pcm_cp_solid, pcm_cp_liq, pcm_k):
    if not (0 <= pcm_location_index <= 16):
        raise ValueError("PCM location index must be between 0 and 16")

    insulation_total = INSULATION_THICKNESS_BASE - pcm_thickness_m
    if insulation_total <= 0:
        raise ValueError("PCM thickness is too large")

    part = insulation_total / 16.0
    left_ins = pcm_location_index * part
    right_ins = insulation_total - left_ins

    layers = [
        (GYPSUM_THICKNESS, MAT_GYPSUM["rho"], MAT_GYPSUM["cp"], MAT_GYPSUM["k"], False),
        (left_ins, MAT_INS["rho"], MAT_INS["cp"], MAT_INS["k"], False),
        (pcm_thickness_m, pcm_rho, pcm_cp_solid, pcm_k, True),
        (right_ins, MAT_INS["rho"], MAT_INS["cp"], MAT_INS["k"], False),
        (OSB_THICKNESS, MAT_OSB["rho"], MAT_OSB["cp"], MAT_OSB["k"], False),
    ]

    x, rho, cp, k, pcm_mask = [], [], [], [], []
    x0 = 0.0
    for thick, r, c, kk, is_pcm in layers:
        n = int(round(thick / dx))
        if n <= 0:
            continue
        for i in range(n):
            x.append(x0 + (i + 0.5) * dx)
            rho.append(r)
            cp.append(c)
            k.append(kk)
            pcm_mask.append(is_pcm)
        x0 += n * dx

    return {
        "x": np.array(x, dtype=float),
        "rho": np.array(rho, dtype=float),
        "cp_base": np.array(cp, dtype=float),
        "k": np.array(k, dtype=float),
        "pcm_mask": np.array(pcm_mask, dtype=bool),
    }


# ============================================================
# SOLVER
# ============================================================
def run_case(weather_df, wall, indoor_temp_c,
             pcm_cp_solid, pcm_cp_liq, pcm_latent_jkg,
             pcm_t_melt_start, pcm_t_melt_end):
    x = wall["x"]
    rho = wall["rho"].copy()
    cp_base = wall["cp_base"].copy()
    k = wall["k"].copy()
    pcm_mask = wall["pcm_mask"].copy()

    n_nodes = len(x)
    n_steps = (len(weather_df) - 1) * STEPS_PER_HOUR

    t_out_eff = piecewise_linear(weather_df["T_outer_effective_C"].to_numpy(dtype=float), DT)

    T = np.linspace(indoor_temp_c, t_out_eff[0], n_nodes)

    q_in = np.zeros(n_steps)
    t_surf_in = np.zeros(n_steps)
    t_surf_out = np.zeros(n_steps)

    for step in range(n_steps):
        Te = t_out_eff[step]

        cp = cp_base.copy()
        if np.any(pcm_mask):
            cp[pcm_mask] = pcm_cp_effective(
                T[pcm_mask], pcm_cp_solid, pcm_cp_liq,
                pcm_latent_jkg, pcm_t_melt_start, pcm_t_melt_end
            )

        k_face = np.zeros(n_nodes - 1)
        for i in range(n_nodes - 1):
            k_face[i] = 2.0 * k[i] * k[i + 1] / (k[i] + k[i + 1])

        a = np.zeros(n_nodes - 1)
        b = np.zeros(n_nodes)
        c = np.zeros(n_nodes - 1)
        d = np.zeros(n_nodes)

        cap0 = rho[0] * cp[0] * DX / DT
        cond_r = k_face[0] / DX
        b[0] = cap0 + H_IN + cond_r
        c[0] = -cond_r
        d[0] = cap0 * T[0] + H_IN * indoor_temp_c

        for i in range(1, n_nodes - 1):
            cap = rho[i] * cp[i] * DX / DT
            cond_l = k_face[i - 1] / DX
            cond_r = k_face[i] / DX
            a[i - 1] = -cond_l
            b[i] = cap + cond_l + cond_r
            c[i] = -cond_r
            d[i] = cap * T[i]

        capN = rho[-1] * cp[-1] * DX / DT
        cond_l = k_face[-1] / DX
        a[-1] = -cond_l
        b[-1] = capN + cond_l + H_OUT
        d[-1] = capN * T[-1] + H_OUT * Te

        T_new = tdma(a, b, c, d)

        Ts_in = (k[0] * T_new[1] / DX + H_IN * indoor_temp_c) / (H_IN + k[0] / DX)
        Ts_out = (k[-1] * T_new[-2] / DX + H_OUT * Te) / (H_OUT + k[-1] / DX)
        q = H_IN * (indoor_temp_c - Ts_in)

        q_in[step] = q
        t_surf_in[step] = Ts_in
        t_surf_out[step] = Ts_out

        T = T_new

    q_last = q_in[-LAST_DAY_STEPS:]
    t_in_last = t_surf_in[-LAST_DAY_STEPS:]
    t_out_last = t_surf_out[-LAST_DAY_STEPS:]
    time_last = np.arange(LAST_DAY_STEPS) * DT / 3600.0

    summary = {
        "qmax_Wm2": float(np.max(q_last)),
        "qmin_Wm2": float(np.min(q_last)),
        "qrange_Wm2": float(np.max(q_last) - np.min(q_last)),
        "Tsurf_in_max_C": float(np.max(t_in_last)),
        "Tsurf_in_min_C": float(np.min(t_in_last)),
        "Tsurf_out_max_C": float(np.max(t_out_last)),
        "Tsurf_out_min_C": float(np.min(t_out_last)),
    }

    last_day_df = pd.DataFrame({
        "time_hr_last_day": time_last,
        "q_in_Wm2": q_last,
        "T_surface_in_C": t_in_last,
        "T_surface_out_C": t_out_last,
    })

    return summary, last_day_df


# ============================================================
# STUDY RUNNER
# ============================================================
def run_location_study(weather_df,
                       pcm_thickness_m=BASE_PCM_THICKNESS_M,
                       pcm_latent_jkg=BASE_PCM_LATENT_JKG,
                       pcm_t_melt_start=BASE_PCM_T_MELT_START,
                       pcm_t_melt_end=BASE_PCM_T_MELT_END,
                       indoor_temp_c=BASE_T_INDOOR_C,
                       study_tag="baseline"):
    base_wall = build_wall_no_pcm(DX)
    base_summary, base_last_day = run_case(
        weather_df=weather_df,
        wall=base_wall,
        indoor_temp_c=indoor_temp_c,
        pcm_cp_solid=BASE_PCM_CP_SOLID,
        pcm_cp_liq=BASE_PCM_CP_LIQ,
        pcm_latent_jkg=pcm_latent_jkg,
        pcm_t_melt_start=pcm_t_melt_start,
        pcm_t_melt_end=pcm_t_melt_end
    )
    qrange_base = base_summary["qrange_Wm2"]

    rows = []
    last_day_store = {}

    for loc in range(17):
        wall = build_wall_with_pcm(
            dx=DX,
            pcm_location_index=loc,
            pcm_thickness_m=pcm_thickness_m,
            pcm_rho=BASE_PCM_RHO,
            pcm_cp_solid=BASE_PCM_CP_SOLID,
            pcm_cp_liq=BASE_PCM_CP_LIQ,
            pcm_k=BASE_PCM_K
        )

        summary, last_day_df = run_case(
            weather_df=weather_df,
            wall=wall,
            indoor_temp_c=indoor_temp_c,
            pcm_cp_solid=BASE_PCM_CP_SOLID,
            pcm_cp_liq=BASE_PCM_CP_LIQ,
            pcm_latent_jkg=pcm_latent_jkg,
            pcm_t_melt_start=pcm_t_melt_start,
            pcm_t_melt_end=pcm_t_melt_end
        )

        r = (qrange_base - summary["qrange_Wm2"]) / qrange_base if qrange_base > 0 else np.nan

        rows.append({
            "study_tag": study_tag,
            "pcm_location_index": loc,
            "pcm_location_label": f"{loc}/16L",
            "pcm_thickness_mm": pcm_thickness_m * 1000.0,
            "pcm_melt_start_C": pcm_t_melt_start,
            "pcm_melt_end_C": pcm_t_melt_end,
            "pcm_latent_kJkg": pcm_latent_jkg / 1000.0,
            "indoor_temp_C": indoor_temp_c,
            "qmax_Wm2": summary["qmax_Wm2"],
            "qmin_Wm2": summary["qmin_Wm2"],
            "qrange_Wm2": summary["qrange_Wm2"],
            "r_daily_last_day": r,
        })
        last_day_store[loc] = last_day_df

    return base_summary, base_last_day, pd.DataFrame(rows), last_day_store


def add_family_plot(df, xcol, ycol, family_col, title, xlabel, ylabel, filename):
    plt.figure(figsize=(11, 6))
    for val in sorted(df[family_col].unique(), key=lambda x: str(x)):
        sub = df[df[family_col] == val].sort_values(xcol)
        plt.plot(sub[xcol], sub[ycol], marker="o", label=str(val))
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


# ============================================================
# BUILD WEATHER AND PLOT BOUNDARY CONDITIONS
# ============================================================
weather_df = build_weather_df()

plt.figure(figsize=(12, 6))
plt.plot(weather_df["period_end"], weather_df["air_temp_C"], label="Outdoor air temperature")
plt.plot(weather_df["period_end"], weather_df["T_outer_effective_C"], label="Effective exterior temperature")
plt.ylabel("Temperature (°C)")
plt.title("4-day Pilani boundary temperatures")
plt.xticks(rotation=45)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "plot_boundary_conditions_4day.png", dpi=300, bbox_inches="tight")
plt.close()


# ============================================================
# 1) BASELINE LOCATION STUDY
# ============================================================
base_summary, base_last_day, baseline_df, baseline_last_days = run_location_study(
    weather_df=weather_df,
    pcm_thickness_m=BASE_PCM_THICKNESS_M,
    pcm_latent_jkg=BASE_PCM_LATENT_JKG,
    pcm_t_melt_start=BASE_PCM_T_MELT_START,
    pcm_t_melt_end=BASE_PCM_T_MELT_END,
    indoor_temp_c=BASE_T_INDOOR_C,
    study_tag="baseline"
)

baseline_df.to_csv(OUT_DIR / "baseline_location_summary.csv", index=False)

baseline_sorted = baseline_df.sort_values("r_daily_last_day", ascending=False)
best_loc = int(baseline_sorted.iloc[0]["pcm_location_index"])
worst_loc = int(baseline_sorted.iloc[-1]["pcm_location_index"])

selected_ts = pd.DataFrame({
    "time_hr_last_day": base_last_day["time_hr_last_day"],
    "q_base_Wm2": base_last_day["q_in_Wm2"],
    "q_best_Wm2": baseline_last_days[best_loc]["q_in_Wm2"],
    "q_worst_Wm2": baseline_last_days[worst_loc]["q_in_Wm2"],
    "Tsurf_base_C": base_last_day["T_surface_in_C"],
    "Tsurf_best_C": baseline_last_days[best_loc]["T_surface_in_C"],
    "Tsurf_worst_C": baseline_last_days[worst_loc]["T_surface_in_C"],
})
selected_ts.to_csv(OUT_DIR / "baseline_selected_timeseries_last_day.csv", index=False)

plt.figure(figsize=(10, 5))
plot_df = baseline_df.sort_values("pcm_location_index")
plt.plot(plot_df["pcm_location_index"], plot_df["r_daily_last_day"], marker="o")
plt.xlabel("PCM location index")
plt.ylabel("r")
plt.title("Baseline: heat-flux fluctuation reduction vs PCM location")
plt.grid(True)
plt.tight_layout()
plt.savefig(OUT_DIR / "plot_baseline_r_vs_location.png", dpi=300, bbox_inches="tight")
plt.close()

plt.figure(figsize=(10, 5))
plt.plot(base_last_day["time_hr_last_day"], base_last_day["q_in_Wm2"], label="Base wall")
plt.plot(baseline_last_days[best_loc]["time_hr_last_day"], baseline_last_days[best_loc]["q_in_Wm2"],
         label=f"Best PCM ({best_loc}/16L)")
plt.plot(baseline_last_days[worst_loc]["time_hr_last_day"], baseline_last_days[worst_loc]["q_in_Wm2"],
         label=f"Worst PCM ({worst_loc}/16L)")
plt.xlabel("Time in last day (hours)")
plt.ylabel("Interior heat flux q (W/m²)")
plt.title("Baseline study: interior heat flux on the last day")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "plot_baseline_q_last_day.png", dpi=300, bbox_inches="tight")
plt.close()


# ============================================================
# 2) MELTING TEMPERATURE STUDY
# ============================================================
mp_rows = []
for t_start, t_end in MELTING_RANGE_CASES:
    _, _, df_case, _ = run_location_study(
        weather_df=weather_df,
        pcm_thickness_m=BASE_PCM_THICKNESS_M,
        pcm_latent_jkg=BASE_PCM_LATENT_JKG,
        pcm_t_melt_start=t_start,
        pcm_t_melt_end=t_end,
        indoor_temp_c=BASE_T_INDOOR_C,
        study_tag=f"mp_{t_start:.0f}_{t_end:.0f}"
    )
    mp_rows.append(df_case)

melting_df = pd.concat(mp_rows, ignore_index=True)
melting_df["family_label"] = (
    melting_df["pcm_melt_start_C"].astype(int).astype(str)
    + "-"
    + melting_df["pcm_melt_end_C"].astype(int).astype(str)
    + " °C"
)
melting_df.to_csv(OUT_DIR / "melting_point_study_summary.csv", index=False)

add_family_plot(
    df=melting_df,
    xcol="pcm_location_index",
    ycol="r_daily_last_day",
    family_col="family_label",
    title="Melting temperature study: r vs PCM location",
    xlabel="PCM location index",
    ylabel="r",
    filename="plot_melting_point_family.png"
)


# ============================================================
# 3) THICKNESS STUDY
# ============================================================
th_rows = []
for th_mm in THICKNESS_CASES_MM:
    _, _, df_case, _ = run_location_study(
        weather_df=weather_df,
        pcm_thickness_m=th_mm / 1000.0,
        pcm_latent_jkg=BASE_PCM_LATENT_JKG,
        pcm_t_melt_start=BASE_PCM_T_MELT_START,
        pcm_t_melt_end=BASE_PCM_T_MELT_END,
        indoor_temp_c=BASE_T_INDOOR_C,
        study_tag=f"th_{th_mm}mm"
    )
    th_rows.append(df_case)

thickness_df = pd.concat(th_rows, ignore_index=True)
thickness_df["family_label"] = thickness_df["pcm_thickness_mm"].round(0).astype(int).astype(str) + " mm"
thickness_df.to_csv(OUT_DIR / "thickness_study_summary.csv", index=False)

add_family_plot(
    df=thickness_df,
    xcol="pcm_location_index",
    ycol="r_daily_last_day",
    family_col="family_label",
    title="Thickness study: r vs PCM location",
    xlabel="PCM location index",
    ylabel="r",
    filename="plot_thickness_family.png"
)


# ============================================================
# 4) HEAT OF FUSION STUDY
# ============================================================
hf_rows = []
for latent_kjkg in HEAT_OF_FUSION_CASES_KJKG:
    _, _, df_case, _ = run_location_study(
        weather_df=weather_df,
        pcm_thickness_m=BASE_PCM_THICKNESS_M,
        pcm_latent_jkg=latent_kjkg * 1000.0,
        pcm_t_melt_start=BASE_PCM_T_MELT_START,
        pcm_t_melt_end=BASE_PCM_T_MELT_END,
        indoor_temp_c=BASE_T_INDOOR_C,
        study_tag=f"hf_{int(latent_kjkg)}"
    )
    hf_rows.append(df_case)

fusion_df = pd.concat(hf_rows, ignore_index=True)
fusion_df["family_label"] = fusion_df["pcm_latent_kJkg"].round(0).astype(int).astype(str) + " kJ/kg"
fusion_df.to_csv(OUT_DIR / "heat_of_fusion_study_summary.csv", index=False)

add_family_plot(
    df=fusion_df,
    xcol="pcm_location_index",
    ycol="r_daily_last_day",
    family_col="family_label",
    title="Heat of fusion study: r vs PCM location",
    xlabel="PCM location index",
    ylabel="r",
    filename="plot_heat_of_fusion_family.png"
)


# ============================================================
# 5) INDOOR TEMPERATURE STUDY
# ============================================================
it_rows = []
for tin in INDOOR_T_CASES_C:
    _, _, df_case, _ = run_location_study(
        weather_df=weather_df,
        pcm_thickness_m=BASE_PCM_THICKNESS_M,
        pcm_latent_jkg=BASE_PCM_LATENT_JKG,
        pcm_t_melt_start=BASE_PCM_T_MELT_START,
        pcm_t_melt_end=BASE_PCM_T_MELT_END,
        indoor_temp_c=tin,
        study_tag=f"Tin_{int(tin)}"
    )
    it_rows.append(df_case)

indoor_df = pd.concat(it_rows, ignore_index=True)
indoor_df["family_label"] = indoor_df["indoor_temp_C"].round(0).astype(int).astype(str) + " °C"
indoor_df.to_csv(OUT_DIR / "indoor_temperature_study_summary.csv", index=False)

add_family_plot(
    df=indoor_df,
    xcol="pcm_location_index",
    ycol="r_daily_last_day",
    family_col="family_label",
    title="Indoor temperature study: r vs PCM location",
    xlabel="PCM location index",
    ylabel="r",
    filename="plot_indoor_temperature_family.png"
)


# ============================================================
# CONSOLE SUMMARY
# ============================================================
print("Done.")
print("All outputs saved in:")
print(OUT_DIR)

print("\nFiles created:")
print("- boundary_conditions_4day.csv")
print("- baseline_location_summary.csv")
print("- melting_point_study_summary.csv")
print("- thickness_study_summary.csv")
print("- heat_of_fusion_study_summary.csv")
print("- indoor_temperature_study_summary.csv")
print("- baseline_selected_timeseries_last_day.csv")
print("- plot_boundary_conditions_4day.png")
print("- plot_baseline_r_vs_location.png")
print("- plot_baseline_q_last_day.png")
print("- plot_melting_point_family.png")
print("- plot_thickness_family.png")
print("- plot_heat_of_fusion_family.png")
print("- plot_indoor_temperature_family.png")

print("\nBaseline best PCM location:")
print(f"  {best_loc}/16L")

print("\nImportant:")
print("  Only the last day is used for qmax, qmin, qrange, and r.")
