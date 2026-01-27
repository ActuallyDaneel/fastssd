import numpy as np
from scipy.linalg import hankel
from ssd_optimized import SSD

def test_hankel_matvec():
    """
    Verifies that _matvec_hankel_fft and _rmatvec_hankel_fft produce
    the same results as explicit matrix multiplication with a Hankel matrix.
    """
    print("Testing Implicit Hankel Matrix-Vector Multiplication...")
    
    # Parameters
    N = 100
    L_col = 40
    L_row = N - L_col + 1
    k = 5 # Number of vectors
    
    # Random signal
    np.random.seed(42)
    v = np.random.randn(N)
    
    # Explicit Hankel Matrix
    # scipy.linalg.hankel(c, r)
    # c is the first column, r is the last row.
    # We want H such that H_ij = v[i+j]
    # Rows i=0..L_row-1
    # Cols j=0..L_col-1
    # First col (j=0): v[0]...v[L_row-1]
    # Last row (i=L_row-1): v[L_row-1]...v[L_row+L_col-2] = v[N-1]
    
    first_col = v[:L_row]
    last_row = v[L_row-1:]
    H = hankel(first_col, last_row)
    
    print(f"Hankel Matrix Shape: {H.shape} (Expected: {L_row}, {L_col})")
    
    # Initialize SSD class (we just need the methods)
    ssd = SSD(Fs=100)
    
    # Test 1: H * X
    print("\nTest 1: H * X")
    X = np.random.randn(L_col, k)
    
    # Explicit
    Y_explicit = H @ X
    
    # Implicit (using current names, will be renamed later)
    # Note: The plan is to rename them, but for now let's check if they exist or use the new names if I refactor first.
    # I will assume I am testing the *logic* first. I'll use the methods as they are currently named in the file, 
    # or if I refactor first, I'll use the new names. 
    # Let's check what's in the file currently. It is `_matvec_hankel`.
    # I will call the method directly.
    
    # Implicit
    Y_implicit = ssd._matvec_hankel_fft(v, X)

    # Compare
    diff = np.linalg.norm(Y_explicit - Y_implicit) / np.linalg.norm(Y_explicit)
    print(f"Relative Error (H*X): {diff:.2e}")
    if diff < 1e-10:
        print("PASS")
    else:
        print("FAIL")
        
    # Test 2: H.T * Y
    print("\nTest 2: H.T * Y")
    Y = np.random.randn(L_row, k)
    
    # Explicit
    Z_explicit = H.T @ Y
    
    # Implicit
    Z_implicit = ssd._rmatvec_hankel_fft(v, Y)
        
    # Compare
    diff_T = np.linalg.norm(Z_explicit - Z_implicit) / np.linalg.norm(Z_explicit)
    print(f"Relative Error (H.T*Y): {diff_T:.2e}")
    if diff_T < 1e-10:
        print("PASS")
    else:
        print("FAIL")

if __name__ == "__main__":
    test_hankel_matvec()
