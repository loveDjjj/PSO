import argparse
import csv
import os

import numpy as np
import yaml

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from TMM.optical_calculator import (
    calculate_absorption,
    calculate_optical_properties_batch,
)


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir_for_file(path):
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)


def validate_structure(materials, thicknesses):
    if not materials:
        raise ValueError("structure.materials must contain at least one layer")
    if len(materials) != len(thicknesses):
        raise ValueError(
            "structure.materials and structure.thickness_um must have the same length "
            f"({len(materials)} != {len(thicknesses)})"
        )
    if any(float(t) < 0 for t in thicknesses):
        raise ValueError("All layer thicknesses must be non-negative")


def save_spectrum_csv(path, wavelengths, reflection, transmission, absorption):
    ensure_dir_for_file(path)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["wavelength_um", "reflection", "transmission", "absorption"])
        for row in zip(wavelengths, reflection, transmission, absorption):
            writer.writerow([f"{float(v):.12g}" for v in row])


def save_spectrum_plot(path, wavelengths, reflection, transmission, absorption, title):
    ensure_dir_for_file(path)
    plt.figure(figsize=(8, 4.5))
    plt.plot(wavelengths, reflection, lw=2, label="Reflection")
    plt.plot(wavelengths, transmission, lw=2, label="Transmission")
    plt.plot(wavelengths, absorption, lw=2, label="Absorption")
    plt.xlabel("Wavelength (um)")
    plt.ylabel("R / T / A")
    plt.ylim(-0.05, 1.05)
    plt.grid(alpha=0.3)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def calculate_from_config(config_path):
    cfg = load_config(config_path)
    structure_cfg = cfg["structure"]
    optical_cfg = cfg.get("optical", {})
    output_cfg = cfg.get("output", {})

    materials = list(structure_cfg["materials"])
    thicknesses = [float(t) for t in structure_cfg["thickness_um"]]
    validate_structure(materials, thicknesses)

    wavelength_range = tuple(float(v) for v in optical_cfg.get("wavelength_range", [3.0, 6.0]))
    num_wavelengths = int(optical_cfg.get("num_wavelengths", 1000))
    database_path = optical_cfg.get("database_path", "./TMM/database")
    incident_angle = np.radians(float(optical_cfg.get("incident_angle_deg", 0.0)))
    polarization = int(optical_cfg.get("polarization", 0))

    structure = {
        "materials": materials,
        "thicknesses": thicknesses,
        "database_path": database_path,
    }

    wavelengths, reflection, transmission = calculate_optical_properties_batch(
        [structure],
        wavelength_range=wavelength_range,
        num_points=num_wavelengths,
        incident_angle=incident_angle,
        polarization=polarization,
        plot_results=False,
    )
    if wavelengths is None:
        raise RuntimeError("TMM calculation failed; check material names and database_path")

    reflection = np.asarray(reflection).reshape(-1)
    transmission = np.asarray(transmission).reshape(-1)
    absorption = np.asarray(calculate_absorption(wavelengths, reflection, transmission)).reshape(-1)

    csv_path = output_cfg.get("csv_path", "./outputs_structure_absorption/absorption_spectrum.csv")
    save_spectrum_csv(csv_path, wavelengths, reflection, transmission, absorption)

    plot_path = output_cfg.get("plot_path")
    if plot_path:
        plot_title = output_cfg.get("plot_title", "Reflection Transmission Absorption Spectrum")
        save_spectrum_plot(plot_path, wavelengths, reflection, transmission, absorption, plot_title)

    print("===== STRUCTURE ABSORPTION =====")
    print("Materials (top -> bottom):", materials)
    print("Thickness (um):", thicknesses)
    print(f"Saved CSV to: {csv_path}")
    if plot_path:
        print(f"Saved plot to: {plot_path}")
    print(f"Absorption min/max: {absorption.min():.6f} / {absorption.max():.6f}")
    return wavelengths, reflection, transmission, absorption


def main():
    parser = argparse.ArgumentParser(description="Calculate absorption spectrum from a YAML structure config.")
    parser.add_argument(
        "-c",
        "--config",
        default="calculate_structure_absorption_config.yaml",
        help="Path to YAML config file.",
    )
    args = parser.parse_args()
    calculate_from_config(args.config)


if __name__ == "__main__":
    main()
