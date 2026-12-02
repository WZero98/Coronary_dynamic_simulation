from __future__ import annotations

import os
import sys

# 本脚本位于 <root>/Scripts/，仓库根 = 上一级
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import matplotlib.pyplot as plt

from SimuCoronary import calibrate_q_scale_to_inlet_peak, BloodFlowParameters, NavierStokes1D, SimulatedVessel, plot_results
from SimuCoronary.geometry import resample_axial_profile

AREA_SCALER = 0.5

def main():
    save_path = os.path.join(_REPO_ROOT, "results", "single_case")
    name = "single_case_20261202"
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    vessel = SimulatedVessel(
        vessel_length_cm=20.0,
        n_cells=400,
        prox_area_cm2=0.13 * AREA_SCALER,
        dist_area_cm2=0.13 * AREA_SCALER,
        prox_position=0.2,
        dist_position=0.8,
        stenosis_ratio=0.8,
        stenosis_position=0.4,
        branch_positions=[0.25, 0.5, 0.75],
        branch_diameters=[float(0.15 * np.sqrt(AREA_SCALER))] * 3,
    )
    areas = vessel.generate_area()
    branch_indices, branch_diameters = vessel.generate_branch()
    print(vessel)

    # fig, ax = plt.subplots(1, 1, figsize=(8, 4), dpi=150)
    # ax.plot(np.arange(1, vessel.n_cells + 1), areas)
    # ax.set_xlabel("Cell Index")
    # ax.set_ylabel("Area (cm²)")
    # ax.set_title("Vessel Area Profile")
    # ax.grid(True)
    # plt.show()

    area_new, length_cm, nx_new, branch_idx_new, branch_d_new = resample_axial_profile(
        area_cm2=areas,
        target_nx=200,
        branch_frame_indices=branch_indices,
        branch_diameters_cm=branch_diameters,
        frame_spacing_cm=0.02,
        length_cm=vessel.vessel_length_cm,
    )

    parameters = BloodFlowParameters()
    solver, meta = calibrate_q_scale_to_inlet_peak(
        area_cm2=area_new,
        vessel_length_cm=length_cm,
        parameters=parameters,
        branch_frame_indices=branch_idx_new,
        branch_diameters_cm=branch_d_new,
        apply_murray_scale=True,
        duration_s=3.0,
        virtual_stent=False
    )
    plot_results(
        solver=solver,
        show=True,
        title=name,
        renderer="browser",
        save_path=os.path.join(save_path, name + ".html"),
    )


if __name__ == "__main__":
    main()