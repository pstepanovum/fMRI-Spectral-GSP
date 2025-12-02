import sys
import numpy as np
import scipy
import sklearn
import nilearn
import matplotlib.pyplot as plt
from nilearn import datasets

print(f"Python:     {sys.version.split()[0]}")
print(f"NumPy:      {np.__version__}")
print(f"SciPy:      {scipy.__version__}")
print(f"Scikit-Lrn: {sklearn.__version__}")
print(f"Nilearn:    {nilearn.__version__}")

print("\n[TEST 1] Checking Internet & Atlas Fetching...")
try:
    # This downloads the small map (Schaefer 400) required for the paper
    atlas = datasets.fetch_atlas_schaefer_2018(n_rois=400, yeo_networks=7, resolution_mm=2)
    print("   [PASS] Schaefer Atlas is ready.")
    print(f"   path: {atlas.maps}")
except Exception as e:
    print(f"   [FAIL] Could not fetch atlas. Error: {e}")
    sys.exit(1)

print("\n[TEST 2] Checking Linear Algebra (Graph Laplacian)...")
try:
    # Simulate a tiny brain with 10 regions
    N = 10
    # Random adjacency
    W = np.random.rand(N, N)
    W = (W + W.T) / 2          # Symmetrize
    np.fill_diagonal(W, 0)
    
    # Compute Laplacian
    D = np.diag(np.sum(W, axis=1))
    L = D - W
    
    # Eigendecomposition (The heavy lifting)
    evals, evecs = np.linalg.eigh(L)
    
    # Check property: First eigenvalue should be close to 0
    if np.abs(evals[0]) < 1e-5:
        print("   [PASS] Eigendecomposition works correctly.")
    else:
        print(f"   [WARN] Eigenvalues look suspicious: {evals[:3]}")
except Exception as e:
    print(f"   [FAIL] Math libraries broken. Error: {e}")
