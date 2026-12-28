import itur
import pyarrow as pa
from numba import njit
import pyarrow.parquet as pq
import pandas as pd
import json
import shutil
import argparse
from sharc.satellite.scripts.plot_globe import plot_globe_with_borders
from sharc.p618 import rain_attenuation_inv_ccdf
from sharc.parameters.parameters_ngso_to_gso import (
    ParametersNGSO2GSO, ParametersGSO, ParametersNGSO, STR_SEPARATOR
)
from datetime import datetime
from pathlib import Path
from sharc.parameters.constants import BOLTZMANN_CONSTANT
from sharc.antenna.antenna_1428 import es_ant_gain_1428
from sharc.support.sharc_geom import CoordinateSystem
from sharc.support.geometry import (
    SimulatorGeometry, ENUReferenceFrame, DWNReferenceFrame, plot_geom
)
from sharc.satellite.ngso.orbit_model import OrbitModel
from sharc.satellite.ngso.pfd_mask import PfdMask, PfdMaskSet
from dataclasses import dataclass
import numpy as np
from tqdm import tqdm
import csv

RESULTS_DIR = "./scenarios/results"
RESULTS_JSON_RESUME_PATH = Path(f"{RESULTS_DIR}/results.json")

DEBUG = False
SELECTION_RNG_STREAM = 1


def plot_scenario(
    global_coord_sys: CoordinateSystem,
    gso_es_geom: SimulatorGeometry,
    gso_ss_geom: SimulatorGeometry,
    ngso_geom: SimulatorGeometry,
):
    fig = plot_globe_with_borders(True, global_coord_sys, False)
    # plot_geom(fig, gso_es_geom, plot_pointing=True)
    plot_geom(fig, gso_es_geom, plot_pointing=True, boresight_length=100*1e5)
    plot_geom(fig, gso_ss_geom)
    plot_geom(fig, ngso_geom)
    # Set the camera position in Plotly
    # show_range = 1e4
    show_range = 8e7
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        scene=dict(
            aspectmode="cube",
            zaxis=dict(
                range=(-show_range / 2, show_range / 2)
            ),
            yaxis=dict(
                range=(-show_range / 2, show_range / 2)
            ),
            xaxis=dict(
                range=(-show_range / 2, show_range / 2)
            ),
            camera=dict(
                # center=dict(x=0, y=0, z=center_of_earth.geom.z_global[0] / show_range / 1e3),
                # eye=dict(x=0, y=0, z=0.7),  # Eye position (above the center)
                # up=dict(x=0, y=1, z=0)      # "Up" is along +y (default is usually +z)
            )
        ),
        legend=dict(
            x=0.02,        # Move to left
            y=0.02,        # Near top
            bgcolor='rgba(255,255,255,1)',  # Optional: semi-transparent background
            bordercolor='black',
            borderwidth=1
        ),
        # width=700,
        # height=700,
    )
    return fig


class MockResultsWriter:
    def __init__(self, *args):
        pass

    @property
    def directory(self):
        return "mock_dir"

    def add_results(self, *args):
        pass

    def flush_results(self):
        pass

    def close(self):
        pass


class ResultsWriter:
    @staticmethod
    def form_results_path(
        directory: str | Path,
        timestamp: str,
        scenario_name: str,
    ):
        return Path(directory) / f"{timestamp}/{scenario_name}"

    def __init__(
        self,
        directory: str | Path,
        inp_file: str | Path,
        scenario_name: str,
        continue_from_timestamp: str | None = None,
        keep_rows: int = 0,
    ):
        """
        If continue_from_timestamp is given, results are appended to the
        existing directory: the first keep_rows rows of each existing
        parquet file are kept and new rows are written after them.
        """
        if continue_from_timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        else:
            timestamp = continue_from_timestamp

        self.directory = ResultsWriter.form_results_path(
            directory,
            timestamp,
            scenario_name,
        )

        if continue_from_timestamp is None:
            self._setup_new_dir(inp_file)
        else:
            self._check_existing_dir()

        # Buffered results:
        #
        # {
        #     "gso_per_iteration|link_a": {
        #         "c": [...],
        #         "cn": [...],
        #         "cni": [...],
        #     },
        #     "gso_per_iteration|link_b": {
        #         "c": [...],
        #         "cn": [...],
        #         "cni": [...],
        #     },
        # }
        self.res = {}

        # One ParquetWriter per attr_name.
        self.writers = {}

        # One Arrow schema per attr_name.
        self.schemas = {}

        # Rows kept from a previous (resumed) run.
        self.keep_rows = keep_rows if continue_from_timestamp else 0

    def _check_existing_dir(self):
        if not self.directory.exists():
            raise ValueError(
                "Cannot send results to a non existing results directory "
                f"{self.directory}"
            )

    def _setup_new_dir(self, inp_file: str | Path):
        self.directory.mkdir(parents=True, exist_ok=False)

        inp_file = Path(inp_file)
        shutil.copy2(inp_file, self.directory / inp_file.name)

    def add_results(self, new_res: dict, attr_name: str):
        # Normalize everything to lists.
        normalized = {}

        for k, v in new_res.items():
            if isinstance(v, np.ndarray):
                if v.size == 1:
                    normalized[k] = [v.item()]
                else:
                    normalized[k] = v.tolist()
            elif np.isscalar(v):
                normalized[k] = [v]
            else:
                normalized[k] = list(v)

        if attr_name not in self.res:
            self.res[attr_name] = normalized
            return

        provided_keys = list(normalized.keys())
        saved_keys = list(self.res[attr_name].keys())

        if (
            any(s not in provided_keys for s in saved_keys)
            or any(p not in saved_keys for p in provided_keys)
        ):
            raise ValueError(
                "You must maintain a specific runtime schema."
            )

        for k in provided_keys:
            self.res[attr_name][k].extend(normalized[k])

    def flush_results(self):
        for attr_name, data in self.res.items():
            lengths = {len(v) for v in data.values()}

            if len(lengths) != 1:
                raise ValueError(
                    f"Inconsistent column lengths for '{attr_name}'."
                )

            if not data:
                continue

            n_rows = len(next(iter(data.values())))

            if n_rows == 0:
                continue

            # Open Parquet file lazily.
            if attr_name not in self.writers and self.keep_rows:
                self._open_resumed_writer(attr_name)

            if attr_name not in self.writers:
                path = self.directory / f"{attr_name}.parquet"

                df = pd.DataFrame(data)

                table = pa.Table.from_pandas(
                    df,
                    preserve_index=False,
                )

                self.schemas[attr_name] = table.schema

                self.writers[attr_name] = pq.ParquetWriter(
                    path,
                    schema=self.schemas[attr_name],
                    compression="zstd",
                )

            # Convert this buffered batch using the established schema.
            df = pd.DataFrame(data)

            table = pa.Table.from_pandas(
                df,
                schema=self.schemas[attr_name],
                preserve_index=False,
            )

            self.writers[attr_name].write_table(table)

            # Clear buffered results while preserving schema.
            for k in data:
                data[k].clear()

    def _tmp_path(self, attr_name: str) -> Path:
        return self.directory / f"{attr_name}.parquet.tmp"

    def _open_resumed_writer(self, attr_name: str):
        """
        Parquet files can't be appended to, so copy the rows kept from
        the previous run into a temporary file and keep writing there.
        close() moves it over the original file.
        """
        path = self.directory / f"{attr_name}.parquet"
        if not path.exists():
            raise ValueError(
                f"Cannot resume: {path} does not exist"
            )
        old = pq.read_table(path)
        if old.num_rows < self.keep_rows:
            raise ValueError(
                f"Cannot resume: {path} has {old.num_rows} rows, "
                f"expected at least {self.keep_rows}"
            )
        self.schemas[attr_name] = old.schema
        self.writers[attr_name] = pq.ParquetWriter(
            self._tmp_path(attr_name),
            schema=old.schema,
            compression="zstd",
        )
        self.writers[attr_name].write_table(old.slice(0, self.keep_rows))

    def close(self, flush: bool = True):
        """
        Close all parquet files. With flush=False, buffered results that
        were not flushed yet are dropped, so the files only hold complete
        chunks (used when the simulation is interrupted, so it can be
        resumed from a chunk boundary).
        """
        if flush:
            self.flush_results()

        for attr_name, writer in self.writers.items():
            writer.close()
            tmp = self._tmp_path(attr_name)
            if tmp.exists():
                tmp.replace(self.directory / f"{attr_name}.parquet")

        self.writers.clear()
        self.schemas.clear()
        self.res.clear()

    @staticmethod
    def count_complete_rows(directory: Path) -> int | None:
        """
        Number of rows present in every gso_per_iteration parquet file of
        a results directory. None if there are no files or any of them
        can't be read (e.g. a run killed without closing the files).
        """
        files = list(Path(directory).glob("gso_per_iteration*.parquet"))
        if not files:
            return None
        try:
            return min(pq.ParquetFile(f).metadata.num_rows for f in files)
        except Exception as e:
            print(f"[WARN] cannot read previous results: {e}")
            return None


@dataclass
class GSOLinkContext:
    """
    All precomputed, time-invariant quantities for one GSO reference link.
    Built once before the time loop; consumed inside it.
    """
    label: str
    par: ParametersGSO

    # Geometry objects
    global_coord_sys: CoordinateSystem
    global_reference_frame: ENUReferenceFrame
    es_geom: SimulatorGeometry
    ss_geom: SimulatorGeometry

    # Precomputed scalars
    frequency_ghz: float
    lmbda: float
    es_rx_ant_d_lmbda: float
    fspl_dB: float              # scalar — distance doesn't change for GSO
    elevation_deg: float

    # Rain attenuation inverse CCDF callable
    rain_inv_ccdf: object       # callable: p -> attenuation [dB]

    # Earth station position, ECEF [m] (for pfd masks)
    es_ecef: np.ndarray = None


def _build_gso_link_context(
    gso_par: ParametersGSO,
    coord: CoordinateSystem | None = None
) -> GSOLinkContext:
    """
    Precompute everything that is static for a given GSO link.
    Mirrors the module-level setup from the original script, but scoped
    to a single ParametersGSO instance.
    """
    es = gso_par.earth_station
    lat, lon = es.lat_deg, es.lon_deg

    # Altitude: derive from topography if not explicitly set
    alt_m = es.alt_m
    if alt_m is None:
        alt_m = itur.topographic_altitude(lat, lon).to(itur.u.m).value

    if coord is not None:
        global_coord_sys = coord
        global_reference_frame = ENUReferenceFrame(
            lat=coord.ref_lat, lon=coord.ref_long, alt=coord.ref_alt
        )
    else:
        global_coord_sys = CoordinateSystem()
        global_coord_sys.set_reference(
            lat, lon, alt_m
        )
        global_reference_frame = ENUReferenceFrame(
            lat=lat, lon=lon, alt=alt_m
        )

    local_reference_frame = ENUReferenceFrame(
        lat=lat, lon=lon, alt=alt_m
    )

    # Earth station geometry (origin of ENU frame)
    es_geom = SimulatorGeometry(1, True, global_reference_frame)
    es_geom.set_local_reference_frame(local_reference_frame)
    es_geom.set_local_coords(
        np.array([0.]), np.array([0.]), np.array([0.])
    )

    # GSO satellite geometry
    ss_geom = SimulatorGeometry(1, True, global_reference_frame)
    ss_geom.set_local_reference_frame(
        DWNReferenceFrame(lat=0., lon=gso_par.orbital_slot_deg, alt=35786e3)
    )
    ss_geom.set_local_coords(
        np.array([0.]), np.array([0.]), np.array([0.]),
        np.array([0.]), np.array([0.])
    )

    # Point the earth station antenna toward the satellite
    phi, theta = es_geom.get_global_pointing_vector_to(ss_geom)
    az, el = phi[0], 90. - theta[0]
    es_geom.set_global_coords(azim=az, elev=el)
    ss_geom.set_local_coords(np.array([0.]), np.array([0.]), np.array([0.]))

    elevation_deg = es_geom.get_local_elevation(ss_geom)

    # Link budget precomputations
    freq_ghz = gso_par.center_freq_GHz
    lmbda = 3e8 / (freq_ghz * 1e9)
    es_rx_ant_d_lmbda = gso_par.rx_antenna_size_m / lmbda

    fspl_dB = float(np.ravel(
        20 * np.log10(es_geom.get_3d_distance_to(ss_geom))
        + 20 * np.log10(freq_ghz*1e3)
        - 27.55
    ).item())

    rain_inv_ccdf = rain_attenuation_inv_ccdf(
        lat, lon,
        freq_ghz * itur.u.GHz,
        elevation_deg,
        alt_m * itur.u.m,
    )

    return GSOLinkContext(
        label=gso_par.full_name,
        par=gso_par,
        global_coord_sys=global_coord_sys,
        global_reference_frame=global_reference_frame,
        es_geom=es_geom,
        ss_geom=ss_geom,
        frequency_ghz=freq_ghz,
        lmbda=lmbda,
        es_rx_ant_d_lmbda=es_rx_ant_d_lmbda,
        fspl_dB=fspl_dB,
        elevation_deg=elevation_deg,
        rain_inv_ccdf=rain_inv_ccdf,
        es_ecef=np.ravel(global_coord_sys.enu2ecef(
            es_geom.x_global, es_geom.y_global, es_geom.z_global
        )).astype(float),
    )


@dataclass
class EarthStationSnapshot:
    """Per-earth-station computed quantities for one time step."""
    ngso_geom: SimulatorGeometry
    off_axis: np.ndarray        # shape: (total_sats,)
    selected: np.ndarray        # indices of Nco closest sats
    ant_rx_gain: np.ndarray     # shape: (Nco,) — NOTE: depends on per-link antenna params


def _group_contexts_by_earth_station(
    gso_contexts: list[GSOLinkContext],
) -> dict[str, list[GSOLinkContext]]:
    """
    Group GSO link contexts by earth station identity.
    Earth stations are considered identical if they share the same
    (lat, lon) rounded to 4 decimal places (~11m precision).
    """
    def es_key(ctx: GSOLinkContext) -> str:
        es = ctx.par.earth_station
        return f"{es.lat_deg:.4f},{es.lon_deg:.4f}"

    # Preserve insertion order within groups
    groups: dict[str, list[GSOLinkContext]] = {}
    for ctx in gso_contexts:
        key = es_key(ctx)
        groups.setdefault(key, []).append(ctx)
    return groups


@njit(cache=True)
def _lin_sum_db_kernel(values_db):
    total = 0.0
    for v in values_db:
        total += 10.0 ** (v / 10.0)
    return 10.0 * np.log10(total)


def _lin_sum_db(values_db) -> float:
    """Power sum of dB values. Empty input / all -inf gives -inf."""
    values = np.asarray(values_db, dtype=np.float64).ravel()
    return float(_lin_sum_db_kernel(values))


def _compute_system_interference(
    ctx: GSOLinkContext,
    sys: ParametersNGSO,
    selected_off_axis: np.ndarray,
    rain_att: float,
    overlap_db: float,
    pfd_per_sat: np.ndarray | None = None,
) -> float:
    """
    Interference power [dBW in ref bandwidth] from one NGSO system's
    selected satellites into one GSO link, including band overlap.

    pfd_per_sat: pfd [dBW/m^2 in ref bandwidth] of each selected satellite
    at the earth station; required for PFD_MASK, unused otherwise.
    """
    tx = sys.tx_model
    if tx.model == "CONSTANT_PFD_AT_GND":
        pfd = tx.pfd_at_ref_bandwidth_dBW_m2
    elif tx.model == "PFD_MASK":
        if pfd_per_sat is None:
            raise ValueError(
                "PFD_MASK needs the pfd of each selected satellite"
            )
        pfd = np.asarray(pfd_per_sat, dtype=float)
    else:
        raise ValueError(f"Unsupported TX model: {tx.model}")

    ant_rx_gain = es_ant_gain_1428(
        selected_off_axis,
        ctx.par.peak_rx_antenna_gain,
        ctx.es_rx_ant_d_lmbda,
    )
    interf_pow_per_sat = (
        pfd
        + 10 * np.log10(ctx.lmbda**2 / (4 * np.pi))
        + ant_rx_gain - rain_att + overlap_db
    )
    return _lin_sum_db(interf_pow_per_sat)


def _compute_gso_link_metrics(
    ctx: GSOLinkContext,
    interf_pow_per_system: dict[str, float],
    rain_att: float,            # scalar for this time step, precomputed by caller
    par: ParametersNGSO2GSO,
) -> dict:
    gso_par = ctx.par

    carrier_pow_dl_per_mhz = (
        gso_par.eirp_dBW_per_carrier - 10 * np.log10(gso_par.bandwidth_MHz)
        + gso_par.peak_rx_antenna_gain - gso_par.added_loss
        - ctx.fspl_dB - rain_att
    )

    # Aggregate interference from all NGSO systems
    interf_pow = _lin_sum_db(list(interf_pow_per_system.values()))

    noise_density = (
        10 * np.log10(BOLTZMANN_CONSTANT)
        + gso_par.peak_rx_antenna_gain
        - gso_par.g_over_t_dB_per_K
    )
    noise_pow = noise_density + 10 * np.log10(par.ref_bandwidth_Hz)

    cn = carrier_pow_dl_per_mhz - noise_pow
    cni = carrier_pow_dl_per_mhz - 10 * np.log10(
        10 ** (noise_pow / 10) + 10 ** (interf_pow / 10)
    )

    def i_to_epfd(i):
        return (
            i - gso_par.peak_rx_antenna_gain
            + 10 * np.log10((4 * np.pi) / ctx.lmbda**2)
        )

    metrics = {"c": carrier_pow_dl_per_mhz, "cn": cn, "cni": cni,
               "i": interf_pow, "epfd": i_to_epfd(interf_pow),
               "gso_rain_att": rain_att}
    for sys_label, i_sys in interf_pow_per_system.items():
        metrics[f"i{STR_SEPARATOR}{sys_label}"] = i_sys
        metrics[f"epfd{STR_SEPARATOR}{sys_label}"] = i_to_epfd(i_sys)

    return metrics


def _select_satellites(
    sys: ParametersNGSO,
    off_axis: np.ndarray,
    elevation: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Apply the system's visibility / GSO arc avoidance filters and pick
    its n_co_channel satellites. Returns the selected off-axis angles.
    """
    return off_axis[_select_satellite_indices(sys, off_axis, elevation, rng)]


def _select_satellite_indices(
    sys: ParametersNGSO,
    off_axis: np.ndarray,
    elevation: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Same selection as _select_satellites, returning the indices of the
    selected satellites in the system's satellite arrays.
    """
    visible = elevation > sys.minimum_elevation
    if sys.gso_protection_avoidance_angle is not None:
        visible &= off_axis > sys.gso_protection_avoidance_angle
    visible_idx = np.flatnonzero(visible)
    off_axis = off_axis[visible]
    elevation = elevation[visible]

    if sys.selection_strategy == "RAND":
        n = min(sys.n_co_channel, len(off_axis))
        selected = rng.choice(len(off_axis), size=n, replace=False)
    elif sys.selection_strategy == "MAX_ELEV":
        selected = np.argsort(-elevation)[:sys.n_co_channel]
    elif sys.selection_strategy == "WC":
        selected = np.argsort(off_axis)[:sys.n_co_channel]
    else:
        raise ValueError(f"Unknown selection strategy {sys.selection_strategy}")

    return visible_idx[selected]


def _load_pfd_masks(
    sys: ParametersNGSO, ref_bandwidth_Hz: float
) -> PfdMaskSet | None:
    """
    For a PFD_MASK system: its masks with, per satellite (in the order the
    satellites are stacked), the mask of its orbit and the dB that converts
    the mask's reference bandwidth to ref_bandwidth_Hz (flat spectrum).
    A file used by several orbits is loaded once. None for other tx models.
    """
    if sys.tx_model.model != "PFD_MASK":
        return None
    files = list(dict.fromkeys(str(f) for f in sys.tx_model.mask_files))
    masks = [PfdMask.load(f) for f in files]
    mask_of_orbit = [files.index(str(f)) for f in sys.tx_model.mask_files]
    mask_of_sat = np.concatenate([
        np.full(p.n_planes * p.sats_per_plane, mask_of_orbit[k])
        for k, p in enumerate(sys.orbits)
    ])
    bw_db = np.array([
        10 * np.log10(ref_bandwidth_Hz / m.ref_bandwidth_Hz) for m in masks
    ])
    return PfdMaskSet(masks, mask_of_sat, bw_db)


def _mask_pfd(
    mask_info: PfdMaskSet,
    sat_ecef: np.ndarray,
    sat_idx: np.ndarray,
    es_ecef: np.ndarray,
) -> np.ndarray:
    """pfd [dBW/m^2 in ref bandwidth] of the satellites sat_idx at es_ecef."""
    return mask_info.pfd_towards(sat_ecef, sat_idx, es_ecef)


def run_simulation(
    par: ParametersNGSO2GSO,
    results_writer: ResultsWriter,
    par_file: Path = None,
    start_from_drop=0,
):
    # One list of orbit models per NGSO system
    orbit_models_per_sys = [
        [
            OrbitModel(
                Nsp=p.sats_per_plane, Np=p.n_planes,
                phasing=p.phasing_deg, long_asc=p.long_asc_deg,
                omega=p.omega_deg, delta=p.inclination_deg,
                hp=p.perigee_alt_km, ha=p.apogee_alt_km,
                Mo=p.initial_mean_anomaly,
                # IGNORE THIS
                model_time_as_random_variable=False,
                t_min=0, t_max=-1,
            )
            for p in sys.orbits
        ]
        for sys in par.ngso_systems
    ]
    n_sats_per_sys = [
        sum(p.n_planes * p.sats_per_plane for p in sys.orbits)
        for sys in par.ngso_systems
    ]

    mask_info_per_sys = [
        _load_pfd_masks(sys, par.ref_bandwidth_Hz) for sys in par.ngso_systems
    ]

    gso_contexts = [_build_gso_link_context(gso_par) for gso_par in par.gso_links]
    es_groups = _group_contexts_by_earth_station(gso_contexts)

    # Band overlap [dB] per (GSO link, NGSO system). 0 dB unless
    # ngso2gso.band_overlap is "FRACTION"; -inf if no overlap.
    fractions = par.band_overlap_fractions()
    overlap_db: dict[str, list[float]] = {}
    for ctx in gso_contexts:
        overlap_db[ctx.label] = []
        for sys in par.ngso_systems:
            ov = fractions[ctx.label][sys.label]
            with np.errstate(divide="ignore"):
                overlap_db[ctx.label].append(float(10 * np.log10(ov)))
            if par.band_overlap != "FULL":
                print(
                    f"[INFO] band overlap {sys.label} -> {ctx.label}: "
                    f"{ov:.4f} ({overlap_db[ctx.label][-1]:.2f} dB)"
                )
    if par.band_overlap == "FULL":
        print("[INFO] band_overlap: FULL, no frequency scaling applied")

    timeline = np.arange(par.min_t_s, par.max_t_s, par.delta_t_s)
    n_steps = len(timeline)

    seed_seq = np.random.SeedSequence(par.seed)
    child_seed_seqs = seed_seq.spawn(n_steps)

    p_rain_all = np.array([
        np.random.default_rng(s).uniform(0, 100)
        for s in child_seed_seqs
    ])  # cheap — just n_steps floats

    # Satellite selection rng is derived from (seed, time step), so a drop
    # selects the same satellites no matter where the run started from.
    # spawn_key length 2 keeps it independent from child_seed_seqs above.
    def selection_rng(step: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence(
            par.seed, spawn_key=(SELECTION_RNG_STREAM, step)
        ))
    # orbital_rng = np.random.RandomState(par.seed)

    # Tune this to your available RAM. At 3232 sats:
    #   chunk=1000  → ~75MB for orbit positions
    #   chunk=10000 → ~750MB
    # par.batch_size
    orig_steps = np.array(range(0, n_steps, par.batch_size))
    actual_steps = orig_steps[orig_steps >= start_from_drop]

    # NOTE: this is cause I'm assuming that we're not missing in-between drops
    # later on
    assert actual_steps[0] == start_from_drop

    start_at_chunk = len(orig_steps) - len(actual_steps)

    already_plotted = False

    for chunk_start in tqdm(
        actual_steps, desc="chunks",
        total=len(orig_steps),
        initial=start_at_chunk
    ):
        chunk_end = min(chunk_start + par.batch_size, n_steps)
        chunk_timeline = timeline[chunk_start:chunk_end]
        chunk_p_rain = p_rain_all[chunk_start:chunk_end]   # (chunk,)

        # --- Batch orbit propagation for this chunk, per NGSO system ---
        # ngso_ecef[k] = (x, y, z), each of shape (n_sats_of_system_k, chunk)
        ngso_ecef = []
        for orbit_models in orbit_models_per_sys:
            positions = [
                o.get_orbit_positions_time_instant(chunk_timeline)
                for o in orbit_models
            ]
            ngso_ecef.append(tuple(
                np.vstack([pos[c] for pos in positions]) * 1e3
                for c in ("sx", "sy", "sz")
            ))

        # --- Batch rain attenuation for this chunk ---
        rain_att_chunk: dict[str, np.ndarray] = {
            ctx.label: ctx.rain_inv_ccdf(chunk_p_rain).value[0]
            for ctx in gso_contexts
        }
        # --- Step loop within chunk ---
        for i in tqdm(range(len(chunk_timeline)), desc="steps", leave=False):
            step_rng = selection_rng(chunk_start + i)
            for es_key, ctx_group in es_groups.items():
                ref_ctx = ctx_group[0]

                # NGSO positions (and elevations) only depend on the earth
                # station location, so compute them once per group. Only the
                # satellites above the system's minimum elevation can be
                # selected, so the per-link off-axis angles are computed for
                # those only (cand_per_sys: their indices, ascending).
                ngso_geom_per_sys = []
                elevation_per_sys = []
                cand_per_sys = []
                cand_geom_per_sys = []
                for k in range(len(par.ngso_systems)):
                    x, y, z = ngso_ecef[k]
                    nx, ny, nz = ref_ctx.global_coord_sys.ecef2enu(
                        x[:, i], y[:, i], z[:, i]
                    )
                    ngso_geom = SimulatorGeometry(n_sats_per_sys[k])
                    ngso_geom.set_global_coords(nx, ny, nz)
                    ngso_geom_per_sys.append(ngso_geom)
                    elevation_per_sys.append(
                        ref_ctx.es_geom.get_local_elevation(ngso_geom)[0]
                    )
                    cand = np.flatnonzero(
                        elevation_per_sys[k]
                        > par.ngso_systems[k].minimum_elevation
                    )
                    cand_geom = SimulatorGeometry(len(cand))
                    cand_geom.set_global_coords(nx[cand], ny[cand], nz[cand])
                    cand_per_sys.append(cand)
                    cand_geom_per_sys.append(cand_geom)

                    if not already_plotted and DEBUG:
                        already_plotted = True
                        plot_scenario(
                            ref_ctx.global_coord_sys,
                            ref_ctx.es_geom, ref_ctx.ss_geom, ngso_geom
                        ).show()

                for ctx in ctx_group:
                    rain_att = rain_att_chunk[ctx.label][i]
                    interf_pow_per_system = {}
                    for k, sys in enumerate(par.ngso_systems):
                        # Off-axis angles depend on where this link's antenna
                        # points (its own GSO satellite), so they must be
                        # computed per link, not per earth station.
                        # Each system selects its own co-channel satellites,
                        # avoiding this link's GSO satellite.
                        cand = cand_per_sys[k]
                        off_cand = ctx.es_geom.get_off_axis_angle(
                            cand_geom_per_sys[k]
                        )[0]
                        sel = _select_satellite_indices(
                            sys, off_cand, elevation_per_sys[k][cand],
                            step_rng
                        )
                        idx = cand[sel]
                        pfd_per_sat = None
                        if mask_info_per_sys[k] is not None:
                            x, y, z = ngso_ecef[k]
                            sat_ecef = np.stack(
                                [x[idx, i], y[idx, i], z[idx, i]], axis=-1
                            )
                            pfd_per_sat = _mask_pfd(
                                mask_info_per_sys[k], sat_ecef, idx,
                                ctx.es_ecef,
                            )
                        interf_pow_per_system[sys.label] = (
                            _compute_system_interference(
                                ctx, sys, off_cand[sel],
                                rain_att, overlap_db[ctx.label][k],
                                pfd_per_sat,
                            )
                        )
                    metrics = _compute_gso_link_metrics(
                        ctx, interf_pow_per_system, rain_att, par
                    )
                    results_writer.add_results(
                        metrics, f"gso_per_iteration{STR_SEPARATOR}{ctx.label}"
                    )

        results_writer.flush_results()

    results_writer.close()


def create_results_writer(
    param_file: Path, par: ParametersNGSO2GSO
):
    # return MockResultsWriter()

    params_text = param_file.read_text()

    if RESULTS_JSON_RESUME_PATH.exists():
        results_json_resume = json.loads(
            RESULTS_JSON_RESUME_PATH.read_text()
        )
    else:
        results_json_resume = {}

    latest_result_dir = None
    if par.scenario_name in results_json_resume:
        latest_result_dir = Path(results_json_resume[par.scenario_name]['latest_res_dir'])

    if latest_result_dir is not None and latest_result_dir.exists():
        latest_file = list(latest_result_dir.glob("*.yaml"))[0]
        latest_file_params_text = latest_file.read_text()
    else:
        latest_file = None
        latest_file_params_text = None

    results_writer = None
    drops_ran = 0
    drops_start = 0

    if latest_file_params_text == params_text:
        drops_ran = ResultsWriter.count_complete_rows(latest_result_dir)
        if drops_ran is not None:
            drops_should_run = len(
                np.arange(par.min_t_s, par.max_t_s, par.delta_t_s)
            )

            if 0 < drops_ran < drops_should_run:
                # results dir is RESULTS_DIR/<timestamp>/<scenario_name>
                timestamp = latest_result_dir.parent.name
                dt = datetime.strptime(timestamp, "%Y%m%d_%H%M%S")
                print(
                    "It seems there already a previous simulation "
                    "with the exact same parameters, started on \n"
                    f"{dt.year}-{dt.month}-{dt.day} {dt.hour}:{dt.minute}:{dt.second}"
                )
                res = None
                while res not in ["Y", "N"]:
                    res = input("Do you wish to continue the previous simulation? [Y/N]")
                    res = res.upper()

                if res == "Y":
                    drops_start = drops_ran
                    results_writer = ResultsWriter(
                        f"{RESULTS_DIR}/", param_file, par.scenario_name,
                        timestamp, keep_rows=drops_start,
                    )

    if results_writer is None:
        results_writer = ResultsWriter(
            f"{RESULTS_DIR}/", param_file, par.scenario_name,
        )

    results_json_resume.setdefault(
        par.scenario_name, {}
    )['latest_res_dir'] = str(results_writer.directory)

    RESULTS_JSON_RESUME_PATH.write_text(json.dumps(
        results_json_resume, sort_keys=True, indent=4
    ))

    return results_writer, drops_start


def write_band_overlap(directory: Path, par: ParametersNGSO2GSO) -> Path:
    """
    Save the interference scale factor applied per (GSO link, NGSO
    system) next to the results, so it is recorded with them.
    Only meaningful with band_overlap: FRACTION.
    """
    data = {
        link: {
            sys_label: {
                "fraction": frac,
                # JSON has no -inf; null means no overlap
                "scale_dB": (
                    float(10 * np.log10(frac)) if frac > 0 else None
                ),
            }
            for sys_label, frac in per_sys.items()
        }
        for link, per_sys in par.band_overlap_fractions().items()
    }
    path = Path(directory) / "band_overlap.json"
    path.write_text(json.dumps(data, indent=4))
    return path


def main():
    parser = argparse.ArgumentParser(
        description="SHARC - Radio Sharing and Compatiblity Monte Carlo Simulator"
    )
    parser.add_argument("-p", "--param-file", help="Path to parameter file")
    # parser.add_argument(
    #     "-ni", "--non-interactive",
    #     help="By default, this cmd may prompt you for answers"
    # )
    args = parser.parse_args()

    if Path(args.param_file).is_absolute():
        param_file = Path(args.param_file)
    else:
        param_file = Path(".") / args.param_file

    par = ParametersNGSO2GSO()
    par.load_parameters_from_file(param_file)
    par.validate("ngso2gso")

    results_writer, drops_ran = create_results_writer(param_file, par)

    print(f"Results will be saved on {results_writer.directory}")
    if par.band_overlap == "FRACTION":
        write_band_overlap(results_writer.directory, par)

    try:
        run_simulation(
            par, results_writer, param_file,
            start_from_drop=drops_ran
        )
    except BaseException:
        # Close the parquet files so they stay readable, dropping the
        # unfinished chunk, so the run can be resumed from a chunk boundary.
        # A failure here must not hide the original error.
        try:
            results_writer.close(flush=False)
        except Exception as close_err:
            print(
                "[WARN] could not close result files cleanly: "
                f"{close_err!r}"
            )
        raise


if __name__ == "__main__":
    main()
