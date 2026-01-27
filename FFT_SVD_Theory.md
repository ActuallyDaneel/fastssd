# Theory: Why FFT Convolution Equals SVD Matrix Operations

This document explains the mathematical theory behind the optimization that replaces explicit matrix operations with FFT-based convolution in Singular Spectrum Decomposition (SSD).

## 1. The Goal: SVD of the Trajectory Matrix
In SSD, we form a **Trajectory Matrix** $X$ from the signal $s = [s_0, s_1, \dots, s_{N-1}]$. This matrix has a **Hankel** structure (constant along anti-diagonals).

For a window length $L$ and $K = N - L + 1$, the matrix $X$ ($L \times K$) looks like this:

$$
X = \begin{bmatrix}
s_0 & s_1 & s_2 & \dots & s_{K-1} \\
s_1 & s_2 & s_3 & \dots & s_K \\
s_2 & s_3 & s_4 & \dots & s_{K+1} \\
\vdots & \vdots & \vdots & \ddots & \vdots \\
s_{L-1} & s_L & s_{L+1} & \dots & s_{N-1}
\end{bmatrix}
$$

Mathematically, the element at row $i$ and column $j$ is:
$$ X_{i,j} = s_{i+j} $$

Standard SVD decomposes this matrix $X = U \Sigma V^T$.

## 2. The Bottleneck
For large signals (e.g., $N=100,000$), $X$ is massive.
- **Memory**: $O(L \cdot K) \approx O(N^2)$.
- **Compute**: Standard SVD takes $O(\min(L,K)^2 \cdot \max(L,K)) \approx O(N^3)$.

## 3. The Solution: Randomized SVD (rSVD)
rSVD allows us to approximate the top $k$ singular components without forming $X$. It only requires two operations:
1.  **Matrix-Vector Multiplication**: $y = X v$
2.  **Transposed Matrix-Vector Multiplication**: $z = X^T u$

If we can compute these fast, we don't need to store $X$.

## 4. The Trick: Matrix Multiplication as Convolution
Let's look at the multiplication $y = X v$, where $v$ is a vector of length $K$.

The $i$-th element of $y$ is the dot product of the $i$-th row of $X$ and $v$:
$$ y_i = \sum_{j=0}^{K-1} X_{i,j} \cdot v_j $$

Substitute the Hankel property $X_{i,j} = s_{i+j}$:
$$ y_i = \sum_{j=0}^{K-1} s_{i+j} \cdot v_j $$

This equation is a **Cross-Correlation**.

### Derivation to Convolution
To see why this is a convolution, let's reverse the vector $v$. Let $v^r$ be the reversed vector such that $v^r_k = v_{K-1-k}$.
Then $v_j = v^r_{K-1-j}$.

The standard definition of discrete convolution $(f * g)[n]$ is:
$$ (f * g)[n] = \sum_{m} f[m] \cdot g[n-m] $$

Our equation $y_i = \sum s_{i+j} v_j$ is exactly the correlation between signal $s$ and vector $v$.
By the **Convolution Theorem**, correlation in the time domain is multiplication in the frequency domain (with a complex conjugate).

$$ \text{Correlation}(s, v) \iff \text{FFT}(s) \cdot \text{FFT}(v)^* $$

Alternatively, using convolution with the reversed vector:
$$ y = s * v^r $$
$$ \text{FFT}(y) = \text{FFT}(s) \cdot \text{FFT}(v^r) $$

## 5. The Transpose Operation ($X^T u$)
Similarly, for $z = X^T u$, where $u$ is a vector of length $L$:
$$ z_j = \sum_{i=0}^{L-1} (X^T)_{j,i} \cdot u_i = \sum_{i=0}^{L-1} X_{i,j} \cdot u_i $$

Substitute $X_{i,j} = s_{i+j}$:
$$ z_j = \sum_{i=0}^{L-1} s_{i+j} \cdot u_i $$

This is **also** a correlation (or convolution with reversed $u$).
$$ z_j = \sum_{i=0}^{L-1} s_{j+i} \cdot u_i $$

This is the correlation of $s$ and $u$.

## 6. Why FFT?
The **Convolution Theorem** states:
$$ f * g = \text{IFFT}(\text{FFT}(f) \cdot \text{FFT}(g)) $$

- **Direct Convolution**: $O(N^2)$ operations (nested loops).
- **FFT Convolution**: $O(N \log N)$ operations.

### Speedup Factor
For $N=10,000$:
- **Explicit Matrix**: $10^8$ operations.
- **FFT**: $10^4 \times 13 \approx 1.3 \times 10^5$ operations.
- **Speedup**: $\approx 1000\times$.

## Summary
1.  **Structure**: The Trajectory Matrix $X$ contains repeated values of $s$ in a structured pattern (Hankel).
2.  **Equivalence**: Multiplying this matrix by a vector sums products of shifted signal segments, which is the definition of convolution.
3.  **Optimization**: We replace the $O(N^2)$ matrix multiplication with $O(N \log N)$ FFT-based convolution.
4.  **Result**: We compute the exact same mathematical result ($Xv$) without ever creating the matrix $X$.
