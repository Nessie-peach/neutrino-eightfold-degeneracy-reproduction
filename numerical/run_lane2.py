import json
import time

import analyze_validity
import make_configuration_figure
import make_figures
import run_prem_validation
import validate_configuration
import validate_grid
import validate_resummation


def main():
    start = time.perf_counter()
    print('::orx:: {"phase":"grid_validation"}', flush=True)
    grid = validate_grid.main()
    print('::orx:: {"step":1,"of":1,"unit":"suite"}', flush=True)
    print('::orx:: {"phase":"validity_domain"}', flush=True)
    validity = analyze_validity.main()
    print('::orx:: {"step":1,"of":1,"unit":"suite"}', flush=True)
    print('::orx:: {"phase":"prem_layered"}', flush=True)
    prem = run_prem_validation.main()
    print('::orx:: {"step":1,"of":1,"unit":"suite"}', flush=True)
    print('::orx:: {"phase":"fig2_4_figures"}', flush=True)
    figures = make_figures.main()
    print('::orx:: {"step":1,"of":1,"unit":"suite"}', flush=True)
    print('::orx:: {"phase":"resummation_validation"}', flush=True)
    resummation = validate_resummation.main()
    print('::orx:: {"step":1,"of":1,"unit":"suite"}', flush=True)
    print('::orx:: {"phase":"configuration_criteria"}', flush=True)
    criteria = validate_configuration.main()
    print('::orx:: {"step":1,"of":1,"unit":"suite"}', flush=True)
    print('::orx:: {"phase":"configuration_figure"}', flush=True)
    make_configuration_figure.main()
    print('::orx:: {"step":1,"of":1,"unit":"suite"}', flush=True)
    elapsed = time.perf_counter() - start
    summary = {
        "grid_max_abs_diff": float(grid["overall_max_abs_diff"]),
        "grid_pass_5e-4": bool(grid["pass"]),
        "dense_max_abs_diff": float(validity["overall_max_abs_diff"]),
        "dense_worst_L_km": float(validity["worst_point"]["L_km"]),
        "dense_worst_E_GeV": float(validity["worst_point"]["E_GeV"]),
        "dense_fraction_above_5e-4": float(validity["fraction_grid_above_threshold"]),
        "prem_calibration_ratio_mean": float(prem["calibration"]["ratio_mean"]),
        "prem_effective_ye": float(prem["calibration"]["effective_uniform_ye"]),
        "prem_fig11_L_le_4000_max_abs_diff": float(
            prem["fig11_comparison"]["analytic_vs_prem_layered"]["L_le_4000km"][
                "max_abs_diff"
            ]
        ),
        "prem_fig11_5000_lt_L_max_abs_diff": float(
            prem["fig11_comparison"]["analytic_vs_prem_layered"][
                "5000_lt_L_le_10000km"
            ]["max_abs_diff"]
        ),
        "fig2_4_panels": len(figures["panels"]),
        "fig2_4_max_abs_analytic_vs_exact": float(
            figures["overall_max_abs_analytic_vs_exact"]
        ),
        "fig2_4_pair_max_abs_analytic": float(
            figures["max_abs_analytic_vs_exact_published_pair"]
        ),
        "fig2_4_consistent_pair_max_abs_analytic": float(
            figures["max_abs_analytic_vs_exact_printed_pairs_consistent"]
        ),
        "fig2_4_inconsistent_pairs": figures["inconsistent_printed_pair_names"],
        "resum_full_200_fixed_max_abs_diff": float(
            resummation["acceptance"]["full_200x200_fixed_four_delta_max_abs_diff"]
        ),
        "resum_full_200_continuous_max_abs_diff": float(
            resummation["acceptance"]["full_200x200_continuous_delta_max_abs_diff"]
        ),
        "resum_full_200_fixed_pass": bool(
            resummation["acceptance"]["full_200x200_fixed_four_delta_pass"]
        ),
        "resum_full_200_continuous_pass": bool(
            resummation["acceptance"]["full_200x200_continuous_delta_pass"]
        ),
        "resum_50x50_fixed_max_abs_diff": float(
            resummation["acceptance"]["four_delta_50x50_max_abs_diff"]
        ),
        "resum_50x50_continuous_max_abs_diff": float(
            resummation["acceptance"]["continuous_delta_50x50_max_abs_diff"]
        ),
        "configuration_qmin_L1290_dm21_5e-5": float(
            criteria["eq30_thresholds"]["delta_pi_over_2"]["L_1290_dm21_5e-5"]["q_min"]
        ),
        "configuration_qmin_L1290_dm21_1e-4": float(
            criteria["eq30_thresholds"]["delta_pi_over_2"]["L_1290_dm21_1e-4"]["q_min"]
        ),
        "configuration_Lmin_q0p01_dm21_5e-5": float(
            criteria["eq30_thresholds"]["delta_pi_over_2"]["L_where_qmin_0p01_dm21_5e-5"]["L_km"]
        ),
        "configuration_Lmin_q0p01_dm21_1e-4": float(
            criteria["eq30_thresholds"]["delta_pi_over_2"]["L_where_qmin_0p01_dm21_1e-4"]["L_km"]
        ),
        "configuration_3pi2_min_qmin_5e-5": float(
            criteria["eq30_thresholds"]["delta_3pi_over_2"][
                "minimum_in_0p5GeV_to_4000km_dm21_5e-5"
            ]["q_min"]
        ),
        "configuration_table_ii_max_abs_diff_GeV": float(
            criteria["table_ii_delta_pi_over_2"]["max_abs_difference_GeV"]
        ),
        "configuration_second_measurement_pair_analytic": float(
            criteria["scenario_a_second_measurement"]["second_measurement_pair"][
                "analytic_max_abs_diff_nu_nubar"
            ]
        ),
        "configuration_second_measurement_pair_exact": float(
            criteria["scenario_a_second_measurement"]["second_measurement_pair"][
                "exact_max_abs_diff_nu_nubar"
            ]
        ),
    }
    print("LANE2_SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    print(f"LANE2_ELAPSED_SECONDS {elapsed:.3f}", flush=True)
    return summary


if __name__ == "__main__":
    main()
