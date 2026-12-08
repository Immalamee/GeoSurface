"""Continue forecast residuals with source-derived normal slope constraints.

Virtual anchors are averages of all available two-sample extrapolations.
They are never labelled as measurements. No nearest anchor or fixed taper.
"""
import numpy as np
from .elliptic_extension import EllipticExtension


def slope_anchors(source, dx=1., dy=1.):
    source = np.asarray(source, dtype=np.float64)
    if source.ndim != 2 or dx <= 0 or dy <= 0:
        raise ValueError('Expected a two-dimensional grid and positive spacing')
    known = np.isfinite(source)
    numerator = np.zeros(source.shape, dtype=np.float64)
    denominator = np.zeros(source.shape, dtype=np.float64)
    cell = min(dx, dy)
    for axis, step in ((0, dy), (1, dx)):
        if source.shape[axis] < 3:
            continue
        a = [slice(None), slice(None)]; b = a.copy(); c = a.copy()
        a[axis] = slice(None, -2); b[axis] = slice(1, -1); c[axis] = slice(2, None)
        a,b,c = tuple(a),tuple(b),tuple(c)
        weight = (cell / step) ** 2
        for previous, near, target in ((a,b,c),(c,b,a)):
            valid = known[previous] & known[near] & ~known[target]
            increment = np.zeros(valid.shape, dtype=np.float64)
            np.subtract(2*source[near], source[previous], out=increment, where=valid)
            numerator[target] += weight * increment
            denominator[target] += weight * valid
    virtual = (~known) & (denominator > 0)
    observed = source.copy()
    np.divide(numerator, denominator, out=observed, where=virtual)
    return observed, known, virtual


def continue_measurements(prediction, source, dx=1., dy=1.):
    observed, known, virtual = slope_anchors(source, dx, dy)
    prediction = np.asarray(prediction)
    if prediction.shape != source.shape:
        raise ValueError('Forecast and measurement grids differ')
    system = EllipticExtension(known | virtual, dx, dy)
    result, report = system.solve(observed, prediction)
    result[known] = np.asarray(source, dtype=np.float32)[known]
    report.update(measured_cells=int(known.sum()), virtual_slope_cells=int(virtual.sum()),
                  virtual_constraints_are_measurements=False,
                  method='global_residual_continuation_with_two_sample_source_slopes')
    if not report['converged']:
        raise ValueError('Measurement continuation did not converge')
    return result, report
