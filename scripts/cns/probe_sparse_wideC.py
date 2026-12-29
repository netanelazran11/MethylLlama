"""
probe_sparse_wideC.py  (CNS task: Scenario B with a wider C grid)
===========================================================================
Scenario B with the C grid of probe_sparse.py extended by 1e3 and 1e4 (the inner CV otherwise selects the edge of
the grid, C = 100, for most folds). Everything else is probe_sparse.py.

Outputs  outputs/cns/sparse/probe_wideC/<A|B>/<rep>/<tag>/  (same files as probe_sparse.py)
For compare_sparse.py the root needs Scenario A beside it:  ln -s ../probe/A outputs/cns/sparse/probe_wideC/A
  python scripts/cns/probe_sparse_wideC.py --scenario B --levels 50,20,10,5,2,1,0.5 --seeds 0,1,2 --reps ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_cns  # noqa: E402

probe_cns.C_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)  # fit_predict reads the module global
import probe_sparse  # noqa: E402

probe_sparse.C_GRID = probe_cns.C_GRID  # recorded in metrics.json

if __name__ == "__main__":
    if "--outdir" not in sys.argv:
        sys.argv += ["--outdir", str(probe_sparse.REPO / "outputs/cns/sparse/probe_wideC")]
    probe_sparse.main()
