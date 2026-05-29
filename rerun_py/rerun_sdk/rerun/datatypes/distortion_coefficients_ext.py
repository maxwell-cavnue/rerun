from __future__ import annotations

import numbers
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa

if TYPE_CHECKING:
    from . import DistortionCoefficientsArrayLike

# Full OpenCV coefficient layout: [k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4].
_NUM_COEFFS = 12


def _to_padded_12(values: Any) -> np.ndarray:
    """Coerce a single coefficient vector to exactly 12 float32, zero-padding the tail.

    Shorter OpenCV forms (4 / 5 / 8 coefficients) are zero-padded to the full 12-slot layout.
    """
    arr = np.asarray(values, dtype=np.float32).ravel()
    if arr.size > _NUM_COEFFS:
        raise ValueError(f"DistortionCoefficients expects at most {_NUM_COEFFS} values, got {arr.size}")
    if arr.size < _NUM_COEFFS:
        arr = np.concatenate([arr, np.zeros(_NUM_COEFFS - arr.size, dtype=np.float32)])
    return arr


class DistortionCoefficientsExt:
    """Extension for [DistortionCoefficients][rerun.datatypes.DistortionCoefficients]."""

    @staticmethod
    def native_to_pa_array_override(data: DistortionCoefficientsArrayLike, data_type: pa.DataType) -> pa.Array:
        from . import DistortionCoefficients

        if isinstance(data, DistortionCoefficients):
            coeffs = _to_padded_12(data.coefficients)
        elif len(data) == 0:  # type: ignore[arg-type]
            coeffs = np.empty((0,), dtype=np.float32)
        elif isinstance(data[0], numbers.Number):  # type: ignore[arg-type, index]  # ty: ignore[not-subscriptable]
            # A single flat vector of coefficients.
            coeffs = _to_padded_12(data)
        else:
            # A sequence of coefficient vectors (or DistortionCoefficients instances).
            rows = [
                _to_padded_12(d.coefficients if isinstance(d, DistortionCoefficients) else d)
                for d in data  # type: ignore[union-attr]  # ty: ignore[not-iterable]
            ]
            coeffs = np.hstack(rows).ravel() if rows else np.empty((0,), dtype=np.float32)

        coeffs = np.ascontiguousarray(coeffs, dtype=np.float32)
        return pa.FixedSizeListArray.from_arrays(coeffs, type=data_type)
