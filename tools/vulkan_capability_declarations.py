"""Hand-maintained Vulkan capability declarations.

Every field the generator cannot derive. Keyed by aten schema.

The generator derives `schema`, `test_cases`, `tests` and `shape_constraints`
from the C++ registrations and the conformance registry; everything here is
a human judgement or a semantic fact about an implementation body.

This module must not import vulkan_conformance or the generated manifest:
the generator imports it, and that would close an import cycle.
"""

from __future__ import annotations

from copy import deepcopy

# These routes have current runtime qualification, NOT published support.  The
# immutable historical source-pin gates still apply to any future promotion.
# In particular this is not an addition to STOCK_COMPOSITE_ROUTES, whose
# supported-route validator must not be bypassed for pending declarations.
REDUCTION_PENDING_PUBLICATION = {}
for _schema, _signature, _dispatch, _leaves in (
    ("aten::max.default", "aten::max(Tensor self) -> Tensor", "PrivateUse1", ["aten::isnan.default", "aten::eq.Tensor_out", "aten::sum.default", "aten::div.Tensor", "aten::masked_fill_.Tensor"]),
    ("aten::min.default", "aten::min(Tensor self) -> Tensor", "PrivateUse1", ["aten::isnan.default", "aten::eq.Tensor_out", "aten::sum.default", "aten::div.Tensor", "aten::masked_fill_.Tensor"]),
    ("aten::prod.default", "aten::prod(Tensor self, *, ScalarType? dtype=None) -> Tensor", "PrivateUse1", ["aten::eq.Scalar_out", "aten::nonzero.default", "aten::cumprod.default", "aten::flip.default"]),
    ("aten::prod.out", "aten::prod.out(Tensor self, *, ScalarType? dtype=None, Tensor(a!) out) -> Tensor(a!)", "CompositeExplicitAutograd", ["aten::prod.default", "aten::resize_.default", "aten::copy_.default"]),
    ("aten::prod.dim_Dimname", "aten::prod.dim_Dimname(Tensor self, str dim, bool keepdim=False, *, ScalarType? dtype=None) -> Tensor", "CompositeImplicitAutograd", ["aten::prod.dim_int"]),
    ("aten::prod.Dimname_out", "aten::prod.Dimname_out(Tensor self, str dim, bool keepdim=False, *, ScalarType? dtype=None, Tensor(a!) out) -> Tensor(a!)", "CompositeImplicitAutograd", ["aten::prod.int_out"]),
    ("aten::isnan.default", "aten::isnan(Tensor self) -> Tensor", "PrivateUse1", []),
    ("aten::masked_fill_.Tensor", "aten::masked_fill_.Tensor(Tensor(a!) self, Tensor mask, Tensor value) -> Tensor(a!)", "PrivateUse1", []),
    ("aten::nonzero.default", "aten::nonzero(Tensor self) -> Tensor", "PrivateUse1", []),
    ("aten::cumprod.default", "aten::cumprod(Tensor self, int dim, *, ScalarType? dtype=None) -> Tensor", "PrivateUse1", []),
    ("aten::flip.default", "aten::flip(Tensor self, int[] dims) -> Tensor", "PrivateUse1", []),
):
    REDUCTION_PENDING_PUBLICATION[_schema] = {
        "schema_signature": _signature, "dispatch": _dispatch,
        "reference": "PyTorch 2.4.0 e4ee3be4063b7c430974252fdf7db42273388d86",
        "source": ("aten/src/ATen/native/ReduceOps.cpp" if "prod" in _schema
                   else "aten/src/ATen/native/ReduceAllOps.cpp"),
        "leaves": _leaves, "publication": "pending_source_pin_validation",
    }
for _schema, _source in {
    "aten::isnan.default": "aten/src/ATen/native/TensorCompare.cpp::isnan",
    "aten::masked_fill_.Tensor": "aten/src/ATen/native/TensorAdvancedIndexing.cpp::masked_fill_",
    "aten::nonzero.default": "aten/src/ATen/native/TensorAdvancedIndexing.cpp::nonzero",
    "aten::flip.default": "aten/src/ATen/native/TensorTransformations.cpp::flip",
    "aten::prod.out": "aten/src/ATen/native/native_functions.yaml::prod.out",
}.items():
    REDUCTION_PENDING_PUBLICATION[_schema]["source"] = _source

# Explicit PyTorch composite route qualified through its Vulkan leaves. This is
# intentionally separate from the direct PrivateUse1 source inventory.
STOCK_COMPOSITE_ROUTE_CONTRACT = {
    "schema": "aten::reshape.default",
    "reference": {
        "pytorch_version": "2.4.0",
        "source": "aten/src/ATen/native/TensorShape.cpp::reshape_symint",
        "routes": [
            "view-compatible geometry -> _reshape_alias",
            "otherwise -> clone(MemoryFormat::Contiguous) -> _unsafe_view",
        ],
    },
    "dependencies": [
        {
            "schema": "aten::_reshape_alias.default",
            "dispatch": "direct_privateuse1",
            "vulkan_leaf": "aten::_reshape_alias.default",
        },
        {
            "schema": "aten::clone.default",
            "dispatch": "stock_generated_privateuse1",
            "vulkan_leaf": "aten::copy_.default",
        },
        {
            "schema": "aten::_unsafe_view.default",
            "dispatch": "stock_generated_privateuse1",
            "vulkan_leaf": "aten::view.default",
        },
    ],
    "evidence_cases": [
        "view.reshape.copy.trainable-seed",
        "view.reshape.offset-copy.second-order",
    ],
}
STOCK_COMPOSITE_ROUTES = {
    STOCK_COMPOSITE_ROUTE_CONTRACT["schema"]: deepcopy(STOCK_COMPOSITE_ROUTE_CONTRACT)
}


def _stock_linear_route_cases() -> tuple[dict[str, object], ...]:
    cases = []
    layouts = ("contiguous", "offset-transposed")
    for layout in layouts:
        ranks = range(1, 9) if layout == "contiguous" else range(3, 9)
        for rank in ranks:
            shape = [2] * (rank - 1) + [3]
            for bias_present in (False, True):
                for state in ("trainable", "frozen-weight", "no-grad"):
                    case_name = (
                        f"linear.rank{rank}.{layout}.bias-"
                        f"{'present' if bias_present else 'absent'}.{state}"
                    )
                    if layout == "offset-transposed":
                        leaf = "mm" if state == "trainable" else "bmm"
                        required = ["aten::matmul", f"aten::{leaf}"]
                        required.append(
                            "aten::clone" if state == "trainable" else "aten::expand"
                        )
                        if bias_present:
                            required.append("aten::add_")
                        route = (
                            "folded_mm_copy" if state == "trainable"
                            else "expanded_bmm"
                        )
                    elif rank == 1 and not bias_present:
                        leaf = "mm"
                        required = ["aten::matmul", "aten::mm", "aten::squeeze_"]
                        route = "promoted_mm_squeeze"
                    elif bias_present:
                        leaf = "addmm"
                        required = ["aten::addmm"]
                        route = "flatten_addmm" if rank != 2 else "addmm"
                    else:
                        leaf = "mm"
                        required = ["aten::matmul", "aten::mm"]
                        if rank > 2:
                            required.append("aten::_unsafe_view")
                        route = "folded_mm"
                    cases.append({
                        "name": case_name,
                        "rank": rank,
                        "layout": layout,
                        "input_shape": shape,
                        "bias_present": bias_present,
                        "state": state,
                        "matrix_leaf": f"aten::{leaf}",
                        "route": route,
                        "required_forward_ops": required,
                        "runtime_counters": {
                            "compute_dispatches_min": 1,
                            "explicit_transfers": 0,
                            "fallbacks": 0,
                        },
                        "second_direction": case_name == "linear.rank2.contiguous.bias-present.trainable",
                    })
    return tuple(cases)


STOCK_LINEAR_ROUTE_CASES = _stock_linear_route_cases()
STOCK_LINEAR_ROUTE_CONTRACT = {
    "schema": "aten::linear.default",
    "reference": {
        "pytorch_version": "2.4.0",
        "source": "aten/src/ATen/native/Linear.cpp::linear",
        "matmul_source": "aten/src/ATen/native/LinearAlgebra.cpp::_matmul_impl",
        "routes": [
            "rank-2 input plus bias -> addmm(input, weight.t(), bias)",
            "rank-1 no-bias -> promoted mm then squeeze_",
            "contiguous higher-rank plus bias -> flatten then addmm",
            "matmul -> fold to mm when source geometry/gradient state permits",
            "otherwise expand/reshape/bmm and restore output view",
            "higher-rank bias after matmul -> in-place broadcast add_",
        ],
    },
    "dependencies": [
        {"schema": "aten::matmul.default", "dispatch": "stock_composite",
         "vulkan_leaf": "aten::mm.default", "alternate_vulkan_leaf": "aten::bmm.default"},
        {"schema": "aten::mm.default", "dispatch": "direct_privateuse1",
         "vulkan_leaf": "aten::mm.default"},
        {"schema": "aten::addmm.default", "dispatch": "direct_privateuse1",
         "vulkan_leaf": "aten::addmm.default"},
        {"schema": "aten::bmm.default", "dispatch": "direct_privateuse1",
         "vulkan_leaf": "aten::bmm.default"},
        {"schema": "aten::add_.Tensor", "dispatch": "direct_privateuse1_add_broadcast",
         "vulkan_leaf": "aten::add_.Tensor"},
        {"schema": "aten::clone.default", "dispatch": "stock_generated_privateuse1",
         "vulkan_leaf": "aten::copy_.default"},
        {"schema": "aten::reshape.default", "dispatch": "stock_composite",
         "vulkan_leaf": "aten::_reshape_alias.default",
         "alternate_vulkan_leaf": "aten::copy_.default"},
        {"schema": "aten::view.default", "dispatch": "direct_privateuse1",
         "vulkan_leaf": "aten::view.default"},
        {"schema": "aten::as_strided.default", "dispatch": "direct_privateuse1",
         "vulkan_leaf": "aten::as_strided.default"},
        {"schema": "aten::expand.default", "dispatch": "stock_composite",
         "vulkan_leaf": "aten::as_strided.default"},
        {"schema": "aten::_unsafe_view.default", "dispatch": "stock_generated_privateuse1",
         "vulkan_leaf": "aten::view.default"},
        {"schema": "aten::t.default", "dispatch": "stock_composite",
         "vulkan_leaf": "aten::as_strided.default"},
        {"schema": "aten::sum_to_size.default", "dispatch": "stock_composite",
         "vulkan_leaf": "aten::sum.dim_IntList"},
    ],
    "evidence_cases": [case["name"] for case in STOCK_LINEAR_ROUTE_CASES],
}
STOCK_COMPOSITE_ROUTES[STOCK_LINEAR_ROUTE_CONTRACT["schema"]] = deepcopy(
    STOCK_LINEAR_ROUTE_CONTRACT
)

STOCK_MATMUL_ROUTE_CONTRACT = {
    "schema": "aten::matmul.default",
    "reference": {
        "pytorch_version": "2.4.0",
        "source": "aten/src/ATen/native/LinearAlgebra.cpp::_matmul_impl",
        "routes": [
            "vector-vector -> dot",
            "matrix-vector -> mv",
            "vector-matrix -> unsqueeze/mm/squeeze",
            "finite G2 batched/broadcasted/selection-dependent fold -> mv/mm/bmm",
        ],
    },
    "dependencies": [
        {"schema": "aten::dot.default", "dispatch": "direct_privateuse1",
         "vulkan_leaf": "aten::dot.default"},
        {"schema": "aten::mv.default", "dispatch": "direct_privateuse1",
         "vulkan_leaf": "aten::mv.default"},
        {"schema": "aten::mm.default", "dispatch": "direct_privateuse1",
         "vulkan_leaf": "aten::mm.default"},
        {"schema": "aten::bmm.default", "dispatch": "direct_privateuse1",
         "vulkan_leaf": "aten::bmm.default"},
    ],
    "evidence_cases": [
        # G2's complete source-owned inventory is additionally mandatory in the
        # generator and manifest validator, including selection/no-grad states.
        "g1.matmul.vv.torch-matmul", "g1.matmul.mv.torch-matmul",
        "g1.matmul.vm.torch-matmul", "g1.matmul.vv.at",
        "g1.matmul.mv.at", "g1.matmul.vm.at",
    ],
}
STOCK_MATMUL_ROUTE_CONTRACT["dependencies"].extend([
    {"schema": "aten::as_strided.default", "dispatch": "direct_privateuse1",
     "vulkan_leaf": "aten::as_strided.default"},
    {"schema": "aten::_copy_from.default", "dispatch": "direct_privateuse1",
     "vulkan_leaf": "aten::_copy_from.default"},
    {"schema": "aten::sum.dim_IntList", "dispatch": "direct_privateuse1",
     "vulkan_leaf": "aten::sum.dim_IntList"},
])
STOCK_COMPOSITE_ROUTES[STOCK_MATMUL_ROUTE_CONTRACT["schema"]] = deepcopy(
    STOCK_MATMUL_ROUTE_CONTRACT
)


def _direct_declaration(*, rank_min: int, rank_max: int, empty: str,
                        autograd: str) -> dict[str, object]:
    return {
        "aliasing": "no_overlap",
        "autograd": autograd,
        "device": {"index": 0, "type": "PrivateUse1"},
        "dtypes": {"inputs": ["float32"], "outputs": ["float32"]},
        "empty": empty,
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": ["strided", "non-overlapping"],
        "out": "not_applicable",
        "ranks": {"max": rank_max, "min": rank_min},
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": ["none"],
        "status": "supported",
    }


def _matmul_declaration() -> dict[str, object]:
    declaration = _direct_declaration(
        rank_min=1, rank_max=8, empty="empty_output_supported",
        autograd="reverse_finite_second_order_witnessed",
    )
    declaration["reason"] = "supported_contract"
    return declaration

DECLARATIONS: dict[str, dict[str, object]] = {
    "aten::matmul.default": _matmul_declaration(),
    "aten::mv.default": _direct_declaration(
        rank_min=2, rank_max=2, empty="empty_output_supported",
        autograd="reverse_finite_second_order_witnessed",
    ),
    'aten::_adaptive_avg_pool2d.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 4,
            "min": 4
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::_adaptive_avg_pool2d_backward.default':     {
        "aliasing": "no_overlap",
        "autograd": "backward_kernel",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 4,
            "min": 4
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::concat.default':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::_copy_from.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "zero_size_noop",
        "execution_contract": "vulkan_copy",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::_copy_from_and_resize.default':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::_local_scalar_dense.default':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::_log_softmax.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::_log_softmax.out':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::_log_softmax_backward_data.out':     {
        "aliasing": "no_overlap",
        "autograd": "backward_kernel",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::_native_multi_head_attention.default':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::_native_multi_head_attention.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::_reshape_alias.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_view_alias",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "metadata_only",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::_softmax.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::_softmax.out':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::_softmax_backward_data.out':     {
        "aliasing": "no_overlap",
        "autograd": "backward_kernel",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::_to_copy.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "zero_size_noop",
        "execution_contract": "vulkan_copy",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::_transform_bias_rescale_qkv.default':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::_upsample_nearest_exact2d.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::_upsample_nearest_exact2d_backward.grad_input':     {
        "aliasing": "same_storage_alias",
        "autograd": "first_order_backward",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "strided_out_supported",
        "ranks": {
            "max": 4,
            "min": 4
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::abs.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::abs.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {"inputs": ["float32"], "outputs": ["float32"]},
        "empty": "empty_deferred",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {"max": 2, "min": 2},
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::abs_.default':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "rejected_before_vulkan",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "explicit_source_rejection",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "rejected"
    },
    'aten::add.Scalar':     {
        "aliasing": "no_overlap",
        "autograd": "reverse_second_order_witnessed",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "supported"
    },
    'aten::add.Scalar_out':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "supported"
    },
    'aten::add.Tensor':     {
        "aliasing": "no_overlap",
        "autograd": "reverse_second_order_witnessed",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::add.out':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::add_.Scalar':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "vulkan_compute",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "supported"
    },
    'aten::add_.Tensor':     {
        "aliasing": "same_storage_alias",
        "autograd": "optimizer_update",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::addcdiv.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::addcdiv_.default':     {
        "aliasing": "same_storage_alias",
        "autograd": "optimizer_update",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::addcmul.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::addcmul_.default':     {
        "aliasing": "same_storage_alias",
        "autograd": "optimizer_update",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::addmm.default':     {
        "aliasing": "no_overlap",
        "autograd": "reverse_finite_second_order_witnessed",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "contiguous",
            "non-overlapping",
            "zero-offset"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::addmm.out':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "contiguous",
            "non-overlapping",
            "zero-offset"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::amax.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "reduction_identity_or_nan",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::amax.out':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "reduction_identity_or_nan",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::amin.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "reduction_identity_or_nan",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::amin.out':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "reduction_identity_or_nan",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::arange.start_out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::argmax.default':     {
        "aliasing": "no_overlap",
        "autograd": "not_differentiable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "int64"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::argmax.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {"inputs": ["float32"], "outputs": ["int64"]},
        "empty": "empty_deferred",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {"max": 2, "min": 2},
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::as_strided.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_view_alias",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "metadata_only",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::atan.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::avg_pool2d.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 4,
            "min": 2
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::avg_pool2d_backward.grad_input':     {
        "aliasing": "same_storage_alias",
        "autograd": "first_order_backward",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "strided_out_supported",
        "ranks": {
            "max": 4,
            "min": 3
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::bernoulli_.float':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::binary_cross_entropy.default':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::binary_cross_entropy_backward.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_backward",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::binary_cross_entropy_backward.grad_input':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_backward",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::bitwise_and.Tensor_out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {"inputs": ["bool"], "outputs": ["bool"]},
        "empty": "empty_deferred",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {"max": 2, "min": 2},
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::bitwise_not.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::bitwise_or.Tensor_out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::bitwise_xor.Tensor_out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::bmm.default':     {
        "aliasing": "no_overlap",
        "autograd": "reverse_finite_second_order_witnessed",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "contiguous",
            "transposed-contiguous",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 3,
            "min": 3
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::bmm.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "contiguous",
            "non-overlapping",
            "zero-offset"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::cat.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::cat.default':     {
        "aliasing": "no_overlap",
        "autograd": "reverse_second_order_witnessed",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 4,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::ceil.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::ceil.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "strided_out_supported",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::clamp.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::clamp_min.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    # Scalar restrictions are enforced in src/vulkan/operators/convolution.cpp:172-174
    # and :209-211; the manifest schema cannot express them (scalar_constraints
    # is limited to none/scalar_supported, and shape_constraints is shape-only).
    # Stage-E transposed witness IDs, result-slot mapping, and their fixed
    # completeness contract are source-owned in validate_vulkan_capabilities.py;
    # generated test_cases/shapes below are derived from the executable registry.
    'aten::convolution.default':     {
        "aliasing": "no_overlap",
        "autograd": "reverse_selected_third_order_witnessed",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 4,
            "min": 4
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::convolution_backward.default':     {
        "aliasing": "no_overlap",
        "autograd": "backward_kernel",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 4,
            "min": 4
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::convolution_backward_overrideable.default':     {
        "aliasing": "no_overlap",
        "autograd": "backward_kernel",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 4,
            "min": 4
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::convolution_overrideable.default':     {
        "aliasing": "no_overlap",
        "autograd": "reverse_first_order_graph_witnessed",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 4,
            "min": 4
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::copy_.default':     {
        "aliasing": "same_storage_alias",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "zero_size_noop",
        "execution_contract": "vulkan_copy",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::div.Tensor':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::div.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::dot.default': _direct_declaration(
        rank_min=1, rank_max=1, empty="empty_output_supported",
        autograd="reverse_finite_second_order_witnessed",
    ),
    'aten::empty.memory_format':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "zero_size_noop",
        "execution_contract": "vulkan_copy",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::empty_strided.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::eq.Scalar_out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "deferred"
    },
    'aten::eq.Tensor_out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {"inputs": ["float32"], "outputs": ["bool"]},
        "empty": "empty_deferred",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {"max": 2, "min": 2},
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::exp.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::fill_.Scalar':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "vulkan_compute",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "supported"
    },
    'aten::ge.Scalar_out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "deferred"
    },
    'aten::ge.Tensor_out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::gelu.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::gelu.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "strided_out_supported",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::gelu_backward.grad_input':     {
        "aliasing": "no_overlap",
        "autograd": "backward_kernel",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::gt.Scalar':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "deferred"
    },
    'aten::gt.Scalar_out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "deferred"
    },
    'aten::gt.Tensor_out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::hardsigmoid.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::hardsigmoid_backward.grad_input':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_backward",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::hardswish_.default':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::hardswish_backward.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_backward",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::hardtanh.default':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::hardtanh_.default':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::hardtanh_backward.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_backward",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::isfinite.default':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {"index": 0, "type": "PrivateUse1"},
        "dtypes": {"inputs": ["float32"], "outputs": ["bool"]},
        "empty": "empty_deferred",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": ["strided", "non-overlapping"],
        "out": "not_applicable",
        "ranks": {"max": 2, "min": 2},
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": ["none"],
        "status": "supported"
    },
    'aten::isfinite.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "rejected_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "schema_absent_from_pytorch_dispatcher",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "rejected"
    },
    'aten::le.Scalar_out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "deferred"
    },
    'aten::le.Tensor_out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::leaky_relu.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::leaky_relu_backward.grad_input':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_backward",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::lerp.Scalar_out':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "supported"
    },
    'aten::lerp_.Scalar':     {
        "aliasing": "same_storage_alias",
        "autograd": "optimizer_update",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "supported"
    },
    'aten::linear.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "contiguous",
            "non-overlapping",
            "zero-offset"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::log.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::log_sigmoid_backward.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_backward",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::log_sigmoid_backward.grad_input':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_backward",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::log_sigmoid_forward.default':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::log_sigmoid_forward.output':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::logit.default':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::logit.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::lt.Scalar':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "deferred"
    },
    'aten::lt.Scalar_out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "deferred"
    },
    'aten::lt.Tensor_out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::masked_select.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_copy_then_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [
            "vulkan_1_2_8bit_storage_int8"
        ],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::max.default':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::max_pool2d_with_indices.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32",
                "int64"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 4,
            "min": 3
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::maximum.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::mean.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_backward",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "reduction_identity_or_nan",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::mean.dim':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "reduction_identity_or_nan",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::mean.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_differentiable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "reduction_identity_or_nan",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::min.default':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::minimum.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::mm.default':     {
        "aliasing": "no_overlap",
        "autograd": "reverse_finite_second_order_witnessed",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "contiguous",
            "non-overlapping",
            "zero-offset"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::mm.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "contiguous",
            "non-overlapping",
            "zero-offset"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::mse_loss.default':     {
        "aliasing": "no_overlap",
        "autograd": "reverse_mse_finite_second_order_witnessed",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 0
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::mse_loss_backward.default':     {
        "aliasing": "no_overlap",
        "autograd": "backward_kernel",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::mul.Scalar':     {
        "aliasing": "no_overlap",
        "autograd": "reverse_second_order_witnessed",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "supported"
    },
    'aten::mul.Scalar_out':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "supported"
    },
    'aten::mul.Tensor':     {
        "aliasing": "no_overlap",
        "autograd": "reverse_second_order_witnessed",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::mul.out':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::mul_.Scalar':     {
        "aliasing": "same_storage_alias",
        "autograd": "optimizer_update",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "supported"
    },
    'aten::mul_.Tensor':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "vulkan_compute",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::native_batch_norm.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::native_batch_norm_backward.default':     {
        "aliasing": "no_overlap",
        "autograd": "backward_kernel",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::native_dropout.default':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::native_dropout_backward.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_backward",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::native_layer_norm.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 4,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::native_layer_norm_backward.default':     {
        "aliasing": "no_overlap",
        "autograd": "backward_kernel",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 4,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::ne.Scalar_out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {"inputs": ["float32"], "outputs": ["bool"]},
        "empty": "empty_deferred",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {"max": 2, "min": 2},
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "supported"
    },
    'aten::ne.Tensor':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {"inputs": ["float32"], "outputs": ["bool"]},
        "empty": "empty_deferred",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {"max": 2, "min": 2},
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::ne.Tensor_out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::neg.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::neg.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {"inputs": ["float32"], "outputs": ["float32"]},
        "empty": "empty_deferred",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {"max": 2, "min": 2},
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::neg_.default':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "rejected_before_vulkan",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "explicit_source_rejection",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "rejected"
    },
    'aten::nll_loss_backward.default':     {
        "aliasing": "no_overlap",
        "autograd": "backward_kernel",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::nll_loss_backward.grad_input':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "strided_out_supported",
        "ranks": {
            "max": 2,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::nll_loss_forward.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::nll_loss_forward.output':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "strided_out_supported",
        "ranks": {
            "max": 2,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::normal_.default':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::pow.Tensor_Scalar_out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "deferred"
    },
    'aten::prod.dim_int':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "reduction_identity_or_nan",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::prod.int_out':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "reduction_identity_or_nan",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::reciprocal.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::relu.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::relu.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {"inputs": ["float32"], "outputs": ["float32"]},
        "empty": "empty_deferred",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {"max": 2, "min": 2},
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::relu_.default':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::ceil_.default':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "rejected_before_vulkan",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "explicit_source_rejection",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "rejected"
    },
    'aten::gelu_.default':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "rejected_before_vulkan",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "explicit_source_rejection",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "rejected"
    },
    'aten::avg_pool2d.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 4,
            "min": 3
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::avg_pool2d_backward.default':     {
        "aliasing": "no_overlap",
        "autograd": "backward_kernel",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 4,
            "min": 3
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::max_pool2d_with_indices_backward.default':     {
        "aliasing": "no_overlap",
        "autograd": "backward_kernel",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 4,
            "min": 3
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::upsample_nearest2d.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 4,
            "min": 4
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::upsample_nearest2d_backward.default':     {
        "aliasing": "no_overlap",
        "autograd": "backward_kernel",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 4,
            "min": 4
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::_upsample_nearest_exact2d.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 4,
            "min": 4
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::_upsample_nearest_exact2d_backward.default':     {
        "aliasing": "no_overlap",
        "autograd": "backward_kernel",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 4,
            "min": 4
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::upsample_bilinear2d.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 4,
            "min": 4
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::upsample_bilinear2d_backward.default':     {
        "aliasing": "no_overlap",
        "autograd": "backward_kernel",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 4,
            "min": 4
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::reshape.default':     {
        "aliasing": "no_overlap",
        "autograd": "reverse_second_order_witnessed",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_copy",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::resize_.default':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::round.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::rsub.Scalar':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "supported"
    },
    'aten::rsub.Scalar_out':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "supported"
    },
    'aten::set_.source_Storage':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::set_.source_Storage_storage_offset':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::set_.default':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::set_.source_Tensor':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::_pin_memory.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "host_pinned_allocation",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::is_pinned.default':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "bool"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "host_pinned_allocation",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::sgn.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::sigmoid.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::sigmoid.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "strided_out_supported",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::sigmoid_.default':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "rejected_before_vulkan",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "explicit_source_rejection",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "rejected"
    },
    'aten::sigmoid_backward.grad_input':     {
        "aliasing": "no_overlap",
        "autograd": "backward_kernel",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::silu.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::silu_backward.grad_input':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_backward",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::sqrt.out':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::stack.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_backward",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "vulkan_copy",
        "inplace": "not_applicable",
        "layouts": [
            "contiguous",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::sub.Scalar':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "supported"
    },
    'aten::sub.Scalar_out':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "supported"
    },
    'aten::sub.Tensor':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::sub.out':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::sub_.Scalar':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "vulkan_compute",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "scalar_supported"
        ],
        "status": "supported"
    },
    'aten::sub_.Tensor':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "vulkan_compute",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::sum.IntList_out':     {
        "aliasing": "no_overlap",
        "autograd": "not_differentiable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "reduction_identity_or_nan",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::sum.default':     {
        "aliasing": "no_overlap",
        "autograd": "reverse_second_order_witnessed",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "reduction_identity_or_nan",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::sum.dim_IntList':     {
        "aliasing": "no_overlap",
        "autograd": "reverse_second_order_witnessed",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "reduction_identity_or_nan",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 3,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::tanh.default':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_or_none",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::tanh.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "strided_out_supported",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::tanh_.default':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_rejected",
        "execution_contract": "rejected_before_vulkan",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "explicit_source_rejection",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "rejected"
    },
    'aten::tanh_backward.grad_input':     {
        "aliasing": "no_overlap",
        "autograd": "backward_kernel",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::threshold_backward.grad_input':     {
        "aliasing": "no_overlap",
        "autograd": "first_order_backward",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::uniform_.default':     {
        "aliasing": "same_storage_alias",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::upsample_bilinear2d.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::upsample_bilinear2d_backward.grad_input':     {
        "aliasing": "same_storage_alias",
        "autograd": "first_order_backward",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "strided_out_supported",
        "ranks": {
            "max": 4,
            "min": 4
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::upsample_nearest2d.out':     {
        "aliasing": "no_overlap",
        "autograd": "not_applicable",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_deferred",
        "execution_contract": "deferred_before_vulkan",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "contiguous_out_required",
        "ranks": {
            "max": 8,
            "min": 0
        },
        "reason": "deferred_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "deferred"
    },
    'aten::upsample_nearest2d_backward.grad_input':     {
        "aliasing": "same_storage_alias",
        "autograd": "first_order_backward",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "strided_out_supported",
        "ranks": {
            "max": 4,
            "min": 4
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::view.default':     {
        "aliasing": "no_overlap",
        "autograd": "reverse_second_order_witnessed",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "metadata_only",
        "inplace": "not_applicable",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 2,
            "min": 2
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
    'aten::zero_.default':     {
        "aliasing": "same_storage_alias",
        "autograd": "optimizer_update",
        "device": {
            "index": 0,
            "type": "PrivateUse1"
        },
        "dtypes": {
            "inputs": [
                "float32"
            ],
            "outputs": [
                "float32"
            ]
        },
        "empty": "empty_output_supported",
        "execution_contract": "vulkan_compute",
        "inplace": "validated_exact_alias_inplace",
        "layouts": [
            "strided",
            "non-overlapping"
        ],
        "out": "not_applicable",
        "ranks": {
            "max": 1,
            "min": 1
        },
        "reason": "supported_contract",
        "required_vulkan_features": [],
        "scalar_constraints": [
            "none"
        ],
        "status": "supported"
    },
}

# Numerical Scalar leaf required by generated MSE mean double backward. The
# finite public MSE graph contract is separate from arbitrary division AD.
DECLARATIONS["aten::div_.Scalar"] = deepcopy(DECLARATIONS["aten::mul_.Scalar"])
DECLARATIONS["aten::div_.Scalar"].update(
    autograd="not_applicable", ranks={"min": 0, "max": 2})

# Deliberately declare new exact schemas as deferred until checked generation
# can publish. Do not turn runtime-only evidence into unchecked supported rows.
for _schema in REDUCTION_PENDING_PUBLICATION:
    if _schema not in DECLARATIONS:
        DECLARATIONS[_schema] = deepcopy(DECLARATIONS["aten::max.default"])
        if _schema == "aten::isnan.default":
            DECLARATIONS[_schema]["dtypes"]["outputs"] = ["bool"]
        elif _schema == "aten::nonzero.default":
            DECLARATIONS[_schema]["dtypes"] = {"inputs": ["bool", "float32"], "outputs": ["int64"]}
        elif _schema == "aten::masked_fill_.Tensor":
            DECLARATIONS[_schema]["dtypes"]["inputs"] = ["float32", "bool"]

# Apply only after cloning deferred helper templates: registration is not promotion.
from tools.vulkan_reduction_publication import PUBLISHED_REDUCTION_SCHEMAS

for _schema in PUBLISHED_REDUCTION_SCHEMAS:
    DECLARATIONS[_schema].update(
        status="supported", reason="supported_contract",
        execution_contract="vulkan_compute", autograd="first_order_or_none",
        aliasing="no_overlap", out="not_applicable", inplace="not_applicable",
        empty=("reduction_identity_or_nan" if _schema == "aten::prod.default"
               else "empty_rejected"),
        dtypes={"inputs": ["float32"], "outputs": ["float32"]},
        ranks={"min": 0, "max": 8},
    )

# Ported operators with CPU-reference tests but no epoch evidence. They are
# declared deferred, not supported: the dtype, rank and autograd fields below are
# placeholders until each one is qualified.
UNQUALIFIED_PORTED_SCHEMAS = (
    "aten::_amp_foreach_non_finite_check_and_unscale_.default",
    "aten::_amp_update_scale_.default",
    "aten::_index_put_impl_.default",
    "aten::_prelu_kernel.default",
    "aten::_prelu_kernel_backward.default",
    "aten::_thnn_fused_gru_cell.default",
    "aten::_thnn_fused_gru_cell_backward.default",
    "aten::_thnn_fused_lstm_cell.default",
    "aten::_thnn_fused_lstm_cell_backward_impl.default",
    "aten::_transformer_encoder_layer_fwd.default",
    "aten::all.all_out",
    "aten::all.out",
    "aten::any.all_out",
    "aten::any.out",
    "aten::arange.default",
    "aten::arange.start",
    "aten::arange.start_step",
    "aten::atan2.out",
    "aten::bernoulli_.Tensor",
    "aten::binary_cross_entropy.out",
    "aten::bincount.default",
    "aten::clamp.Tensor_out",
    "aten::clamp_.default",
    "aten::clamp_max.Tensor_out",
    "aten::clamp_max.out",
    "aten::clamp_max_.default",
    "aten::clamp_min.Tensor_out",
    "aten::clamp_min_.default",
    "aten::copysign.out",
    "aten::cos.out",
    "aten::cumsum.out",
    "aten::div.Tensor_mode",
    "aten::div.out_mode",
    "aten::elu.out",
    "aten::elu_.default",
    "aten::elu_backward.grad_input",
    "aten::embedding_dense_backward.default",
    "aten::equal.default",
    "aten::erf.out",
    "aten::floor.out",
    "aten::floor_divide.default",
    "aten::floor_divide.out",
    "aten::fmax.out",
    "aten::fmin.out",
    "aten::fmod.Scalar_out",
    "aten::fmod.Tensor_out",
    "aten::gather.out",
    "aten::glu.out",
    "aten::glu_backward.default",
    "aten::glu_backward.grad_input",
    "aten::hardswish.default",
    "aten::hardswish.out",
    "aten::hardtanh.out",
    "aten::hardtanh_backward.grad_input",
    "aten::huber_loss.default",
    "aten::huber_loss.out",
    "aten::huber_loss_backward.default",
    "aten::huber_loss_backward.out",
    "aten::hypot.out",
    "aten::index.Tensor_out",
    "aten::index_add.out",
    "aten::index_add_.default",
    "aten::index_select.default",
    "aten::leaky_relu_.default",
    "aten::lerp.Tensor_out",
    "aten::linalg_vector_norm.out",
    "aten::linspace.out",
    "aten::logaddexp.out",
    "aten::logical_and.out",
    "aten::logical_and_.default",
    "aten::logical_not.out",
    "aten::logical_or.out",
    "aten::logical_xor.out",
    "aten::logspace.out",
    "aten::masked_fill_.Scalar",
    "aten::masked_scatter_.default",
    "aten::max.dim",
    "aten::min.dim",
    "aten::mish.out",
    "aten::mish_backward.default",
    "aten::native_group_norm_backward.default",
    "aten::pow.Scalar_out",
    "aten::pow.Tensor_Tensor_out",
    "aten::pow_.Scalar",
    "aten::pow_.Tensor",
    "aten::random_.from",
    "aten::random_.to",
    "aten::reflection_pad1d.default",
    "aten::reflection_pad2d.default",
    "aten::reflection_pad3d.default",
    "aten::remainder.Scalar_Tensor",
    "aten::remainder.Scalar_Tensor_out",
    "aten::remainder.Scalar_out",
    "aten::remainder.Tensor_out",
    "aten::replication_pad1d.default",
    "aten::replication_pad2d.default",
    "aten::replication_pad3d.default",
    "aten::roll.default",
    "aten::rsqrt.out",
    "aten::rsub.Tensor",
    "aten::scatter.src_out",
    "aten::scatter.value_out",
    "aten::scatter_.src",
    "aten::scatter_.value",
    "aten::scatter_add.out",
    "aten::scatter_add_.default",
    "aten::sign.out",
    "aten::silu_.default",
    "aten::sin.out",
    "aten::smooth_l1_loss.default",
    "aten::smooth_l1_loss.out",
    "aten::smooth_l1_loss_backward.default",
    "aten::smooth_l1_loss_backward.grad_input",
    "aten::softplus.out",
    "aten::softplus_backward.grad_input",
    "aten::sort.default",
    "aten::sort.stable",
    "aten::std.correction",
    "aten::std_mean.correction",
    "aten::threshold_backward.default",
    "aten::topk.default",
    "aten::tril.out",
    "aten::triu.out",
    "aten::unfold.default",
    "aten::unfold_backward.default",
    "aten::var.correction",
    "aten::var_mean.correction",
    "aten::where.self",
    "aten::where.self_out",
    "aten::xlogy.OutScalar_Other",
    "aten::xlogy.OutScalar_Self",
    "aten::xlogy.OutTensor",
)
for _schema in UNQUALIFIED_PORTED_SCHEMAS:
    if _schema in DECLARATIONS:
        raise ValueError(_schema + ": already declared")
    DECLARATIONS[_schema] = _direct_declaration(
        rank_min=0, rank_max=8, empty="empty_deferred", autograd="not_applicable")
    DECLARATIONS[_schema].update(
        status="deferred", reason="deferred_contract",
        execution_contract="deferred_before_vulkan")

__all__ = ["DECLARATIONS", "REDUCTION_PENDING_PUBLICATION",
           "UNQUALIFIED_PORTED_SCHEMAS"]
