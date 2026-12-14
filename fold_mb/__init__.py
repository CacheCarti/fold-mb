from .arrangement import HyperplaneArrangement
from .nbc_pfd import (
    canonical_comp_indices,
    flat_jet_simple_coefficients,
    fold_mb_nbc_reduce,
    symbolic_support_pass1,
)
from .finite_field import (
    build_nbc_ansatz_basis,
    crt_list,
    crt_pair,
    fold_mb_nbc_eval_point,
    pass2_modp,
    reconstruct_nbc_blackbox,
    rref_nullspace_modp_flint,
    rref_solve_modp_flint,
    thiele_detect_degrees_modp,
    wang_rational_reconstruct,
)
from .laporta import (
    build_and_solve_sunset_laporta,
    reduce_mb_family,
    reduce_sunset_mb_rhs_fold,
    verify_sunset_numerical_d52,
)
from .epsilon import fold_mb_epsilon_resolve, torsion_projector_eval
from .mb_shift_algebra import (
    generate_mb_shift_equations,
    generate_sunset_mb_shift_equations,
    mb_contour_shift_factor,
    mb_operator_ratio,
    mb_parameter_shift_factor,
)
from .barnes_pruner import prune_barnes_lemmas
from .feynman_to_mb import (
    global_symanzik_to_mb,
    loop_by_loop_feynman_to_mb,
    symanzik_from_graph,
    symanzik_from_propagators,
)
from .diff_eq import (
    blueprint_c_elliptic_eps_form,
    build_diff_eq_system,
    build_sunset_diff_eq,
    extract_sector_picard_fuchs,
    gauge_transform_connection,
    mb_differentiate_kinematic,
    polylog_canonical_eps_form,
    verify_connection_flatness,
)
from .minkowski import (
    apply_feynman_i0_prescription,
    evaluate_mb_laurent_with_numerics,
    find_valid_mb_contour,
    integrate_mb_numerical,
    optimize_mb_contour,
)
from .nonlinear import (
    adjugate_sylvester_peel,
    baikov_tangent_vectors,
    fold_nonlinear_resultant_pfd,
    generate_baikov_cut_syzygies,
    gram_matrix_from_scalar_products,
    nullstellensatz_peel_modp,
    solve_baikov_spanning_cut_laporta,
    stratified_nonlinear_pfd,
    sylvester_circuit_peel,
)
from .exporters import (
    export_diff_eq,
    export_laurent_series,
    export_nbc_pfd,
)

__version__ = "1.2.0"

__all__ = [
    "__version__",
    "HyperplaneArrangement",
    "fold_mb_nbc_reduce",
    "canonical_comp_indices",
    "symbolic_support_pass1",
    "flat_jet_simple_coefficients",
    "crt_pair",
    "crt_list",
    "wang_rational_reconstruct",
    "pass2_modp",
    "fold_mb_nbc_eval_point",
    "rref_nullspace_modp_flint",
    "rref_solve_modp_flint",
    "build_nbc_ansatz_basis",
    "thiele_detect_degrees_modp",
    "reconstruct_nbc_blackbox",
    "build_and_solve_sunset_laporta",
    "reduce_mb_family",
    "reduce_sunset_mb_rhs_fold",
    "verify_sunset_numerical_d52",
    "fold_mb_epsilon_resolve",
    "torsion_projector_eval",
    "mb_contour_shift_factor",
    "mb_operator_ratio",
    "mb_parameter_shift_factor",
    "generate_mb_shift_equations",
    "generate_sunset_mb_shift_equations",
    "prune_barnes_lemmas",
    "symanzik_from_graph",
    "symanzik_from_propagators",
    "global_symanzik_to_mb",
    "loop_by_loop_feynman_to_mb",
    "mb_differentiate_kinematic",
    "build_diff_eq_system",
    "build_sunset_diff_eq",
    "verify_connection_flatness",
    "gauge_transform_connection",
    "extract_sector_picard_fuchs",
    "polylog_canonical_eps_form",
    "blueprint_c_elliptic_eps_form",
    "apply_feynman_i0_prescription",
    "find_valid_mb_contour",
    "optimize_mb_contour",
    "integrate_mb_numerical",
    "evaluate_mb_laurent_with_numerics",
    "sylvester_circuit_peel",
    "adjugate_sylvester_peel",
    "fold_nonlinear_resultant_pfd",
    "nullstellensatz_peel_modp",
    "stratified_nonlinear_pfd",
    "gram_matrix_from_scalar_products",
    "baikov_tangent_vectors",
    "generate_baikov_cut_syzygies",
    "solve_baikov_spanning_cut_laporta",
    "export_nbc_pfd",
    "export_laurent_series",
    "export_diff_eq",
]


