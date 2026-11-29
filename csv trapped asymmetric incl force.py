# -*- coding: utf-8 -*-
"""
Created on Tue Nov 17 13:51:03 2026

@author: Celes
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import norm

k_B = 1.380649e-23
T = 293.15                  # 20 degrees C in Kelvin
T_ERROR = 1.0               # ±1 K
POSITION_ERROR_PIXELS = 2.0  # ±2 pixels
CONVERSION = 9.0498e-09     # metres per pixel
SIGMA_POSITION = POSITION_ERROR_PIXELS * CONVERSION

MAX_LAG_FRACTION = 0.25
TRACK_ID = 0
START_FRAME = None
END_FRAME = None

def load_data(filename, FPS):

    data = pd.read_csv(filename)
    data.columns = data.columns.str.strip()

    required = [
        "FRAME",
        "POSITION_X",
        "POSITION_Y"
    ]

    if not all(c in data.columns for c in required):

        with open(filename, "r", encoding="utf-8-sig") as f:
            lines = f.readlines()

        header_row = None

        for i, line in enumerate(lines):
            if all(c in line for c in required):
                header_row = i
                break

        if header_row is None:
            raise ValueError(
                "Cannot find FRAME, POSITION_X "
                "and POSITION_Y columns."
            )

        data = pd.read_csv(
            filename,
            skiprows=header_row
        )

        data.columns = data.columns.str.strip()

    for col in required:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    if "TRACK_ID" in data.columns:

        data["TRACK_ID"] = pd.to_numeric(
            data["TRACK_ID"], errors="coerce"
        )

        data = data[
            data["TRACK_ID"] == TRACK_ID
        ]

    data = data.dropna(subset=required)

    if START_FRAME is not None:
        data = data[
            data["FRAME"] >= START_FRAME
        ]

    if END_FRAME is not None:
        data = data[
            data["FRAME"] <= END_FRAME
        ]

    data = data.sort_values("FRAME")

    if data["FRAME"].duplicated().any():
        raise ValueError(
            "Multiple detections in one frame. "
            "Check the selected TRACK_ID."
        )

    if len(data) < 10:
        raise ValueError(
            "Not enough valid tracked positions."
        )

    frames = data["FRAME"].to_numpy().astype(int)

    # Relative time in seconds
    t = (frames - frames[0]) / FPS

    # Convert pixels into metres
    x = data["POSITION_X"].to_numpy() * CONVERSION
    y = data["POSITION_Y"].to_numpy() * CONVERSION

    return frames, t, x, y

def plot_positions(t, x, y, laser_current):

    x_nm = (x - np.mean(x)) * 1e9
    y_nm = (y - np.mean(y)) * 1e9

    plt.figure(figsize=(9, 4))

    plt.plot(t, x_nm, linewidth=0.8)

    plt.xlabel("Time (s)")
    plt.ylabel("X displacement (nm)")
    plt.title(f"X Position vs Time - {laser_current:.1f} mA")

    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(9, 4))

    plt.plot(t, y_nm, linewidth=0.8)

    plt.xlabel("Time (s)")
    plt.ylabel("Y displacement (nm)")
    plt.title(f"Y Position vs Time - {laser_current:.1f} mA")

    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_trajectory(x, y, laser_current):

    x_nm = (x - np.mean(x)) * 1e9
    y_nm = (y - np.mean(y)) * 1e9

    plt.figure(figsize=(6, 6))

    plt.plot(
        x_nm,
        y_nm,
        linewidth=0.6,
        label="Bead trajectory"
    )

    plt.scatter(
        0,
        0,
        color="red",
        marker="x",
        s=70,
        label="Mean position"
    )

    plt.xlabel("X displacement (nm)")
    plt.ylabel("Y displacement (nm)")

    plt.title(
        f"Trapped Bead Trajectory - {laser_current:.1f} mA"
    )

    plt.axis("equal")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

def probability_distributions(x, y, laser_current):

    std = []

    for position, direction in [(x, "X"), (y, "Y")]:

        displacement_nm = (
            position - np.mean(position)
        ) * 1e9

        mu, sigma = norm.fit(displacement_nm)

        fitted_x = np.linspace(
            displacement_nm.min(),
            displacement_nm.max(),
            400
        )

        plt.figure(figsize=(7, 5))

        plt.hist(
            displacement_nm,
            bins=30,
            density=True,
            alpha=0.6,
            label="Experimental data"
        )

        plt.plot(
            fitted_x,
            norm.pdf(fitted_x, mu, sigma),
            "r-",
            linewidth=2,
            label="Gaussian fit"
        )

        plt.xlabel(
            f"{direction} displacement (nm)"
        )

        plt.ylabel("Probability density (nm$^{-1}$)")

        plt.title(
            f"{direction} Probability Distribution "
            f"- {laser_current:.1f} mA"
        )

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

        print(
            f"{direction} standard deviation: "
            f"{sigma:.4f} nm"
        )

        std.append(sigma)

    tot_std = np.sqrt(
        (std[0])**2 + (std[1])**2
    )

    return tot_std

def calculate_msd(frames, x, y, FPS):

    max_lag = max(
        2,
        int((frames[-1] - frames[0]) * MAX_LAG_FRACTION)
    )

    frame_lookup = {
        frame: i for i, frame in enumerate(frames)
    }

    lag_times = []
    msd_x_values = []
    msd_y_values = []
    msd_2d_values = []

    msd_x_errors = []
    msd_y_errors = []

    pair_counts = []

    sigma_displacement = np.sqrt(2) * SIGMA_POSITION
    for lag in range(1, max_lag + 1):

        dx_squared = []
        dy_squared = []

        for i, frame in enumerate(frames):

            next_index = frame_lookup.get(frame + lag)

            if next_index is not None:

                dx = x[next_index] - x[i]
                dy = y[next_index] - y[i]

                dx_squared.append(dx**2)
                dy_squared.append(dy**2)

        if len(dx_squared) < 10:
            continue

        dx_squared = np.array(dx_squared)
        dy_squared = np.array(dy_squared)

        n = len(dx_squared)

        msd_x = np.mean(dx_squared)
        msd_y = np.mean(dy_squared)

        # Statistical uncertainty (standard error of the mean)
        stat_error_x = np.std(dx_squared, ddof=1) / np.sqrt(n)
        stat_error_y = np.std(dy_squared, ddof=1) / np.sqrt(n)

        # Propagated TrackMate localisation uncertainty
        loc_error_x = np.sqrt(
            np.sum(
                (2 * np.sqrt(dx_squared) * sigma_displacement)**2
            )
        ) / n

        loc_error_y = np.sqrt(
            np.sum(
                (2 * np.sqrt(dy_squared) * sigma_displacement)**2
            )
        ) / n

        # Combine uncertainties in quadrature
        error_x = np.sqrt(stat_error_x**2 + loc_error_x**2)
        error_y = np.sqrt(stat_error_y**2 + loc_error_y**2)

        lag_times.append(lag / FPS)

        msd_x_values.append(msd_x)
        msd_y_values.append(msd_y)

        msd_2d_values.append(msd_x + msd_y)

        msd_x_errors.append(error_x)
        msd_y_errors.append(error_y)

        pair_counts.append(n)

    return (
        np.array(lag_times),
        np.array(msd_x_values),
        np.array(msd_y_values),
        np.array(msd_2d_values),
        np.array(pair_counts),
        np.array(msd_x_errors),
        np.array(msd_y_errors)
    )

def trapped_particle(tau, A, tau_c):

    return A * (
        1 - np.exp(-tau / tau_c)
    )

def fit_msd_yeast(
    tau,
    msd_x,
    msd_y,
    msd_x_errors,
    msd_y_errors,
    tot_std,
    laser_current
):

    results = {}
    stiffness = []
    stiffness_errors = []

    for direction, msd, msd_errors in [
        ("X", msd_x, msd_x_errors),
        ("Y", msd_y, msd_y_errors)
    ]:

        msd_nm2 = msd * 1e18
        errors_nm2 = msd_errors * 1e18

        A_guess = np.max(msd_nm2)

        tau_guess = max(
            tau[len(tau)//4],
            1e-9
        )

        # Weighted curve fitting
        params, covariance = curve_fit(
            trapped_particle,
            tau,
            msd_nm2,
            p0=[A_guess, tau_guess],
            sigma=errors_nm2,
            absolute_sigma=True,
            bounds=(0, np.inf),
            maxfev=20000
        )

        A_nm2, tau_c = params

        errors = np.sqrt(np.diag(covariance))

        A_error = errors[0]
        tau_error = errors[1]

        A_m2 = A_nm2 * 1e-18

        # Trap stiffness
        k = 2 * k_B * T / A_m2

        # Propagate temperature and fitted A uncertainty
        k_error = k * np.sqrt(
            (T_ERROR / T)**2 +
            (A_error / A_nm2)**2
        )

        results[direction] = {
            "A": A_nm2,
            "A_error": A_error,
            "tau_c": tau_c,
            "tau_error": tau_error,
            "k": k,
            "k_error": k_error
        }

        # Generate fitted curve from fitted parameters
        tau_fit = np.linspace(0, np.max(tau), 500)

        msd_fit = trapped_particle(
            tau_fit,
            A_nm2,
            tau_c
        )

        # Plot experimental data with error bars
        plt.figure(figsize=(8, 5))

        plt.errorbar(
            tau,
            msd_nm2,
            yerr=errors_nm2,
            fmt='o',
            markersize=4,
            capsize=3,
            elinewidth=1,
            label=f"Experimental {direction} MSD"
        )

        # Plot fitted exponential curve
        plt.plot(
            tau_fit,
            msd_fit,
            'r-',
            linewidth=2,
            label=(
                f"Exponential fit\n"
                f"A = {A_nm2:.2f} nm²\n"
                f"τc = {tau_c:.4f} s"
            )
        )

        plt.xlabel("Time lag (s)")
        plt.ylabel("MSD (nm$^2$)")

        plt.title(
            f"Probiotic Particle: {direction} MSD "
            f"at {laser_current:.1f} mA"
        )

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

        print(f"\n{direction} direction at {laser_current:.1f} mA:")

        print(f"MSD plateau: {A_nm2:.3f} ± {A_error:.3f} nm²")
        print(f"Relaxation time: {tau_c:.6f} ± {tau_error:.6f} s")
        print(f"Trap stiffness: {k * 1e6:.6f} ± {k_error * 1e6:.6f} pN/µm")

        stiffness.append(k)
        stiffness_errors.append(k_error)

        # Combine X and Y stiffnesses
    tot_k = np.sqrt(
        stiffness[0]**2 + stiffness[1]**2
    )

    tot_k_error = np.sqrt(
        (stiffness[0] / tot_k * stiffness_errors[0])**2 +
        (stiffness[1] / tot_k * stiffness_errors[1])**2
    )

    # Ensure tot_std is a scalar in metres
    tot_std = float(np.asarray(tot_std).squeeze())

    # Calculate force in Newtons
    force_N = tot_k * tot_std

    # Convert to pN
    force = force_N * 1e-12

    # Propagate uncertainty
    sigma_error = POSITION_ERROR_PIXELS
    force_error_N = np.sqrt(
        (tot_std * tot_k_error)**2 +
        (tot_k * sigma_error)**2
    )

    force_error = force_error_N * 1e-12

    print(
        f"\nTrapping force at {float(laser_current):.1f} mA: "
        f"{force:.6f} ± {force_error:.6f} pN"
    )

    return results, force, force_error

def final_vals(data, FPS, laser_current):

    frames, t, x, y = load_data(data, FPS)
    plot_positions(t, x, y, laser_current)
    plot_trajectory(x, y, laser_current)
    tot_std = probability_distributions(
        x, y, laser_current
    )

    (
        tau,
        msd_x,
        msd_y,
        msd_2d,
        pair_counts,
        msd_x_errors,
        msd_y_errors
    ) = calculate_msd(
        frames, x, y, FPS
    )

    results, trap_force, force_error = fit_msd_yeast(
        tau,
        msd_x,
        msd_y,
        msd_x_errors,
        msd_y_errors,
        tot_std,
        laser_current
    )

    return trap_force, force_error

FPS = 93.458
laser_current = np.array([
    35, 
    40,
    45,
    50,
    55, 
    60, 
    65,
    70,
    75,
    80,
    85,
    90
], dtype=float)

files = [
     "Probiotic 35mA_spots.csv",
     "Probiotic 40mA_spots.csv",
     "Probiotic 45mA_spots.csv",
     "Probiotic 50mA_spots.csv",
     "Probiotic 55mA_spots.csv", 
     "Probiotic 60mA_spots.csv",
     "Probiotic 65mA_spots.csv",
     "Probiotic 70mA_spots.csv",
     "Probiotic 75mA_spots.csv",
     "Probiotic 80mA_spots.csv",
     "Probiotic 85mA_spots.csv",
     "Probiotic 90mA_spots.csv"
]

trapping_force = []
trapping_force_errors = []

for filename, current in zip(files, laser_current):

    force, force_error = final_vals(
        filename,
        FPS,
        current
    )

    trapping_force.append(force)
    trapping_force_errors.append(force_error)

    print(
        f"\nLaser current: {current:.3f} mA"
        f" | Trapping force: {force:.6f}"
        f" ± {force_error:.6f} pN"
    )