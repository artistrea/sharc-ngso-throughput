"""
Tests for the PFD_MASK tx model of ngso_to_gso (Rec. ITU-R S.1503-3
(latitude, azimuth, elevation) pfd masks).

Covers the satellite-frame angles of S.1503-3 § D6.4.5, the mask lookup
rules of § C4.1 / § D5.1.5 (nearest latitude table, bilinear interpolation
in azimuth / elevation, last valid value outside the table), the parameter
checks, and that a run with a uniform mask gives exactly the same
interference as CONSTANT_PFD_AT_GND at the equivalent level.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from sharc.ngso_to_gso import run_simulation
from sharc.parameters.parameters_ngso_to_gso import (
    ParametersNGSO2GSO, STR_SEPARATOR,
)
from sharc.satellite.ngso.pfd_mask import PfdMask, satellite_mask_angles

R_E = 6378.137e3
H = 550e3


def ecef(lat_deg, lon_deg, r):
    """Point at geocentric (lat, lon) and radius r."""
    la, lo = np.radians(lat_deg), np.radians(lon_deg)
    return np.array([r * np.cos(la) * np.cos(lo),
                     r * np.cos(la) * np.sin(lo),
                     r * np.sin(la)])


class SatelliteMaskAnglesTest(unittest.TestCase):
    """Angles in the satellite frame of S.1503-3 § D6.4.5."""

    def setUp(self):
        """One satellite over (0, 0)."""
        self.sat = ecef(0, 0, R_E + H)[None, :]

    def test_nadir_point_is_az0_el0(self):
        """The sub-satellite point is along Y: (az, el) = (0, 0)."""
        lat, az, el = satellite_mask_angles(self.sat, ecef(0, 0, R_E))
        np.testing.assert_allclose(
            [lat[0], az[0], el[0]], [0, 0, 0], atol=1e-9
        )

    def test_east_point_has_positive_azimuth(self):
        """X points east: a ground point east of nadir has az > 0, el = 0."""
        _, az, el = satellite_mask_angles(self.sat, ecef(0, 5, R_E))
        self.assertGreater(az[0], 0)
        self.assertAlmostEqual(el[0], 0, places=9)

    def test_north_point_has_positive_elevation(self):
        """Z points north: a ground point north of nadir has el > 0, az = 0."""
        _, az, el = satellite_mask_angles(self.sat, ecef(5, 0, R_E))
        self.assertGreater(el[0], 0)
        self.assertAlmostEqual(az[0], 0, places=9)

    def test_angle_value(self):
        """Nadir angle of a ground point east of nadir, from plane geometry."""
        g = ecef(0, 5, R_E)
        s = self.sat[0]
        cos_nadir = np.dot(g - s, -s) / (
            np.linalg.norm(g - s) * np.linalg.norm(s))
        expected = np.degrees(np.arccos(cos_nadir))
        _, az, _ = satellite_mask_angles(self.sat, g)
        self.assertAlmostEqual(az[0], expected, places=9)

    def test_latitude_is_geocentric(self):
        """The latitude used to pick the table is the satellite's."""
        lat, _, _ = satellite_mask_angles(ecef(30, 40, R_E + H)[None, :],
                                          ecef(30, 40, R_E))
        self.assertAlmostEqual(lat[0], 30, places=9)


class PfdMaskLookupTest(unittest.TestCase):
    """Lookup rules of S.1503-3 § C4.1 and § D5.1.5."""

    def setUp(self):
        """Two latitude tables; pfd = az + 10 el (+ 100 at lat 10)."""
        az = np.array([-10.0, 0.0, 10.0])
        el = np.array([-10.0, 0.0, 10.0])
        table = az[:, None] + 10 * el[None, :]
        self.mask = PfdMask([0.0, 10.0], az, el,
                            np.stack([table, table + 100]), 40e3)

    def test_grid_point(self):
        """Values on the grid are returned as given."""
        self.assertEqual(self.mask.pfd(0, 10, -10), 10 - 100)

    def test_bilinear(self):
        """Between grid points the value is bilinear (exact for a plane)."""
        self.assertAlmostEqual(float(self.mask.pfd(0, 2.5, 4.0)), 2.5 + 40)

    def test_nearest_latitude(self):
        """The table with the nearest latitude is used, not interpolated."""
        self.assertEqual(self.mask.pfd(4.9, 0, 0), 0)
        self.assertEqual(self.mask.pfd(5.1, 0, 0), 100)
        self.assertEqual(self.mask.pfd(-30, 0, 0), 0)

    def test_outside_uses_last_value(self):
        """Outside the azimuth / elevation range the edge value is used."""
        self.assertEqual(self.mask.pfd(0, 50, -50), 10 - 100)

    def test_load_roundtrip(self):
        """A mask written to .npz loads back unchanged."""
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "m.npz"
            np.savez(f, lat_deg=self.mask.lat_deg,
                     azimuth_deg=self.mask.azimuth_deg,
                     elevation_deg=self.mask.elevation_deg,
                     pfd_dBW_m2=self.mask.pfd_dBW_m2, ref_bandwidth_Hz=40e3)
            m = PfdMask.load(f)
        np.testing.assert_array_equal(m.pfd_dBW_m2, self.mask.pfd_dBW_m2)
        self.assertEqual(m.ref_bandwidth_Hz, 40e3)

    def test_bad_shape_rejected(self):
        """The pfd table must match the axes."""
        with self.assertRaises(ValueError):
            PfdMask([0.0], [0.0, 1.0], [0.0, 1.0], np.zeros((1, 2, 3)), 1e6)


def write_uniform_mask(path: Path, pfd: float, ref_bw_hz: float):
    """Mask that gives the same pfd everywhere."""
    ax = np.array([-90.0, 90.0])
    np.savez(path, lat_deg=np.array([-90.0, 90.0]), azimuth_deg=ax,
             elevation_deg=ax, pfd_dBW_m2=np.full((2, 2, 2), pfd),
             ref_bandwidth_Hz=ref_bw_hz)


def params(tx_model: dict, n_orbits: int = 2) -> ParametersNGSO2GSO:
    """Small two-station scenario with one NGSO system."""
    link = {
        "label": "GW", "orbital_slot_deg": -102.75,
        "center_freq_GHz": 19.95, "bandwidth_MHz": 36.0,
        "eirp_dBW_per_carrier": 59.5, "peak_rx_antenna_gain": 65.4,
        "rx_antenna_size_m": 13.2, "g_over_t_dB_per_K": 41.4,
        "station_type": "GW",
    }
    stations = [
        {"label": "Las Vegas", "lat_deg": 36.19, "lon_deg": -115.18,
         "alt_m": 600.0},
        {"label": "Kansas", "lat_deg": 39.07, "lon_deg": -94.6,
         "alt_m": 300.0},
    ]
    orbits = [
        {"n_planes": 24, "sats_per_plane": 20, "inclination_deg": 53.0,
         "phasing_deg": 3.0, "perigee_alt_km": 550.0, "apogee_alt_km": 550.0},
        {"n_planes": 12, "sats_per_plane": 20, "inclination_deg": 43.0,
         "phasing_deg": 1.0, "perigee_alt_km": 470.0, "apogee_alt_km": 490.0,
         "omega_deg": 90.0},
    ][:n_orbits]
    raw = {"ngso2gso": {
        "version": 2, "scenario_name": "mask", "seed": 7,
        "delta_t_s": 10.0, "min_t_s": 0.0, "max_t_s": 300.0,
        "batch_size": 10, "minimum_elevation": 10.0,
        "selection_strategy": "WC",
        "ngso_systems": [{
            "label": "NGSO", "n_co_channel": 4,
            "gso_protection_avoidance_angle": 4.0,
            "tx_model": tx_model, "orbits": orbits,
        }],
        "gso_links": [{**link, "earth_station": es} for es in stations],
    }}
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "p.yaml"
        f.write_text(yaml.safe_dump(raw))
        par = ParametersNGSO2GSO()
        par.load_parameters_from_file(f)
    par.validate("ngso2gso")
    return par


class MemoryResultsWriter:
    """Keeps results in memory."""

    def __init__(self):
        """Start with no results."""
        self.rows = {}

    def add_results(self, new_res: dict, attr_name: str):
        """Store one row of results."""
        self.rows.setdefault(attr_name, []).append(dict(new_res))

    def flush_results(self):
        """Nothing to flush."""

    def close(self, *args, **kwargs):
        """Nothing to close."""


class PfdMaskModelTest(unittest.TestCase):
    """PFD_MASK parameters and simulation."""

    def setUp(self):
        """Temporary folder for mask files."""
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        """Remove the mask files."""
        self._tmp.cleanup()

    def test_mask_files_required(self):
        """PFD_MASK without mask_files is rejected."""
        with self.assertRaises(ValueError):
            params({"model": "PFD_MASK"})

    def test_one_mask_per_orbit(self):
        """mask_files must have one entry per orbit."""
        f = self.tmp / "m.npz"
        write_uniform_mask(f, -140.0, 40e3)
        with self.assertRaisesRegex(ValueError, "one file per orbit"):
            params({"model": "PFD_MASK", "mask_files": [str(f)]})

    def test_uniform_mask_equals_constant_pfd(self):
        """
        A uniform mask of -140 dB(W/m^2) in 40 kHz is -126.02 in 1 MHz
        (flat spectrum): interference must equal CONSTANT_PFD_AT_GND at that
        level, step by step.
        """
        files = []
        for k in range(2):
            files.append(str(self.tmp / f"m{k}.npz"))
            write_uniform_mask(Path(files[-1]), -140.0, 40e3)
        pfd_1mhz = -140.0 + 10 * np.log10(1e6 / 40e3)

        runs = {}
        for name, tx in (
            ("mask", {"model": "PFD_MASK", "mask_files": files}),
            ("const", {"model": "CONSTANT_PFD_AT_GND",
                       "pfd_at_ref_bandwidth_dBW_m2": float(pfd_1mhz)}),
        ):
            w = MemoryResultsWriter()
            run_simulation(params(tx), w)
            runs[name] = w.rows
        self.assertEqual(runs["mask"].keys(), runs["const"].keys())
        for key in runs["mask"]:
            got = np.array([r["i"] for r in runs["mask"][key]])
            exp = np.array([r["i"] for r in runs["const"][key]])
            self.assertTrue(np.isfinite(exp).any())
            np.testing.assert_allclose(got, exp, rtol=0, atol=1e-9)
            col = f"i{STR_SEPARATOR}NGSO"
            got_sys = np.array([r[col] for r in runs["mask"][key]])
            np.testing.assert_allclose(got_sys, exp, rtol=0, atol=1e-9)

    def test_mask_offset_shifts_interference_exactly(self):
        """A constant added to the mask shifts interference by it."""
        rng = np.random.default_rng(0)
        ax = np.arange(-70.0, 71.0, 10.0)
        lat = np.arange(-60.0, 61.0, 20.0)
        table = rng.uniform(-170, -130, (len(lat), len(ax), len(ax)))
        rows = {}
        for shift in (0.0, 21.0):
            files = []
            for k in range(2):
                f = self.tmp / f"r{k}_{shift}.npz"
                np.savez(f, lat_deg=lat, azimuth_deg=ax, elevation_deg=ax,
                         pfd_dBW_m2=table + shift, ref_bandwidth_Hz=40e3)
                files.append(str(f))
            w = MemoryResultsWriter()
            tx = {"model": "PFD_MASK", "mask_files": files}
            run_simulation(params(tx), w)
            rows[shift] = w.rows
        for key in rows[0.0]:
            a = np.array([r["i"] for r in rows[0.0][key]])
            b = np.array([r["i"] for r in rows[21.0][key]])
            np.testing.assert_allclose(b - a, 21.0, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
