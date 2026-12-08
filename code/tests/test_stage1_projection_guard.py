import tempfile
import unittest
from pathlib import Path

import numpy as np

from geosurface_plugin.grid_data import GridHeader, read_grd, write_grd
from geosurface_plugin.reconstruction_engine import SurfaceData, _project_stratigraphy


class Stage1ProjectionGuardTests(unittest.TestCase):
    def _surfaces(self, lower):
        n = lower.shape[0]
        header = GridHeader(n, n, 0, n - 1, 0, n - 1)
        known = np.broadcast_to(np.arange(n)[None, :] < 30, lower.shape).copy()
        upper = np.zeros_like(lower, dtype=np.float32)
        rows = []
        for index, values in enumerate((upper, lower)):
            rows.append(SurfaceData(str(index), str(index), Path('unused'), index,
                                    header, values.copy(), known.copy(), 10.0,
                                    float(index * 10)))
        return rows

    def test_widespread_floor_projection_blocks_acceptance(self):
        n = 100
        lower = np.full((n, n), 10.0, dtype=np.float32)
        lower[:, 30:] = -3.0
        surfaces = self._surfaces(lower)
        outputs = [surface.values.copy() for surface in surfaces]
        result, diag = _project_stratigraphy(outputs, surfaces, True)
        self.assertEqual(diag['status'], 'BLOCKED_SPATIAL_ARTIFACT')
        self.assertGreater(diag['floor_plateaus'][0]['new_fraction'], .5)
        for before, after in zip(outputs, result):
            np.testing.assert_array_equal(before, after)

    def test_preexisting_floor_plateau_is_also_blocked(self):
        n = 100
        lower = np.full((n, n), 10.0, dtype=np.float32)
        lower[:, 30:] = .25
        surfaces = self._surfaces(lower)
        outputs = [surface.values.copy() for surface in surfaces]
        result, diag = _project_stratigraphy(outputs, surfaces, True)
        self.assertEqual(diag['status'], 'BLOCKED_SPATIAL_ARTIFACT')
        self.assertEqual(diag['floor_plateaus'][0]['new_near_floor'], 0)
        self.assertGreater(diag['floor_plateaus'][0]['near_floor_fraction'], .5)
        np.testing.assert_array_equal(result[1], lower)

    def test_local_violation_is_projected(self):
        n = 100
        lower = np.full((n, n), 10.0, dtype=np.float32)
        lower[60:70, 70:80] = -3.0
        surfaces = self._surfaces(lower)
        result, diag = _project_stratigraphy([s.values for s in surfaces], surfaces, True)
        self.assertTrue(diag['applied'])
        self.assertEqual(diag['crossings_after'], 0)
        np.testing.assert_array_equal(result[1][surfaces[1].known], lower[surfaces[1].known])

    def test_grd_writer_publishes_complete_file(self):
        header = GridHeader(11, 9, 0, 10, 0, 8)
        values = np.arange(99, dtype=np.float32).reshape(header.shape)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'grid.grd'
            write_grd(path, header, values)
            parsed, actual = read_grd(path)
            self.assertEqual(parsed, header)
            np.testing.assert_array_equal(actual, values)
            self.assertEqual(list(Path(tmp).glob('*.tmp')), [])


if __name__ == '__main__':
    unittest.main()
