// FastSSD Slide Deck - Interactive Diagrams Engine
// Maastricht University Bachelor Thesis - Andreas Binder

// Slide index tracking for diagram resets
window.initDiagrams = function(slideIndex) {
    if (slideIndex === 3) {
        resetFFT();
        drawFFTStep(0);
    } else if (slideIndex === 4) {
        resetRSVD();
        drawRSVDStep(0);
    } else if (slideIndex === 6) {
        drawNoiseChart();
    } else if (slideIndex === 7) {
        drawScalingChart();
    }
};

// ----------------------------------------------------
// 1. FFT IMPLICIT CONVOLUTION DIAGRAM (SLIDE 4)
// ----------------------------------------------------
let fftStep = 0;
const maxFFTSteps = 4;

function resetFFT() {
    fftStep = 0;
    document.getElementById('exp-fft').textContent = "Step 0: Traditional matrix-vector multiplication requires building the large N x L trajectory matrix explicitly.";
}

function nextFFTStep() {
    if (fftStep < maxFFTSteps) {
        fftStep++;
        drawFFTStep(fftStep);
    }
}

function prevFFTStep() {
    if (fftStep > 0) {
        fftStep--;
        drawFFTStep(fftStep);
    }
}

function drawFFTStep(step) {
    const svg = document.getElementById('svg-fft');
    svg.innerHTML = ''; // Clear previous SVG
    
    // Core styling definitions
    const style = document.createElementNS('http://www.w3.org/2000/svg', 'style');
    style.textContent = `
        .box { fill: #0f132a; stroke: #DCA73C; stroke-width: 1.5; stroke-dasharray: 4 4; fill-opacity: 0.8; transition: all 0.5s; }
        .box-active { stroke: #06B6D4; stroke-width: 2.5; stroke-dasharray: none; fill: rgba(6, 182, 212, 0.1); }
        .vector { fill: #1e293b; stroke: #94A3B8; stroke-width: 1.5; transition: all 0.5s; }
        .vector-active { fill: rgba(6, 182, 212, 0.2); stroke: #06B6D4; }
        .vector-gold { fill: rgba(220, 167, 60, 0.2); stroke: #DCA73C; }
        .arrow { stroke: #94A3B8; stroke-width: 2; fill: none; marker-end: url(#arrowhead); transition: all 0.5s; }
        .arrow-active { stroke: #06B6D4; stroke-width: 3; }
        .text-label { font-family: 'Inter', sans-serif; font-size: 11px; fill: #F8FAFC; text-anchor: middle; }
        .text-bold { font-weight: bold; }
        .fade-in { animation: fadeIn 0.5s forwards; }
        @keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
    `;
    svg.appendChild(style);

    // Defs for arrowhead
    const defs = document.createElementNS('http://www.w3.org/2000/svg', 'defs');
    const marker = document.createElementNS('http://www.w3.org/2000/svg', 'marker');
    marker.setAttribute('id', 'arrowhead');
    marker.setAttribute('viewBox', '0 0 10 10');
    marker.setAttribute('refX', '5');
    marker.setAttribute('refY', '5');
    marker.setAttribute('markerWidth', '6');
    marker.setAttribute('markerHeight', '6');
    marker.setAttribute('orient', 'auto-start-reverse');
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', 'M 0 0 L 10 5 L 0 10 z');
    path.setAttribute('fill', '#94A3B8');
    marker.appendChild(path);
    defs.appendChild(marker);
    svg.appendChild(defs);

    const exp = document.getElementById('exp-fft');

    if (step === 0) {
        exp.innerHTML = "<strong>Step 0: Traditional Matrix Product</strong><br>Explicitly constructs a massive trajectory matrix and multiplies it directly. This consumes a huge amount of memory.";
        
        // Draw Matrix M
        drawRect(svg, 60, 40, 100, 180, "box", "M (N x L)");
        drawText(svg, 110, 130, "Explicit Matrix M", "text-label text-bold");
        
        // Draw Vector X
        drawRect(svg, 190, 40, 25, 180, "vector", "X (L)");
        drawText(svg, 202, 130, "X", "text-label text-bold");
        
        // Equals sign
        drawText(svg, 245, 130, "=", "text-label text-bold", 18);
        
        // Result Y
        drawRect(svg, 275, 40, 25, 180, "vector-gold", "Y (N)");
        drawText(svg, 287, 130, "Y", "text-label text-bold");
        
        // Complexity label
        drawText(svg, 390, 130, "Memory: O(NL)\nSVD: O(NL^2)", "text-label", 12);

    } else if (step === 1) {
        exp.innerHTML = "<strong>Step 1: Sliding Window Relationship</strong><br>Notice the trajectory matrix is just shifting windows of the signal. The product is actually a sliding cross-correlation.";
        
        // Signal vector v
        drawRect(svg, 50, 40, 25, 180, "vector", "v (N)");
        drawText(svg, 62, 130, "v", "text-label text-bold");
        
        // Sliding window brackets
        drawBrace(svg, 90, 60, 90, 130, "Sliding Window L");
        
        // Vector X
        drawRect(svg, 190, 40, 25, 180, "vector-active", "X");
        drawText(svg, 202, 130, "X", "text-label text-bold");
        
        // Operations
        drawText(svg, 250, 130, "Correlation", "text-label", 12);
        drawArrow(svg, 225, 130, 285, 130, "arrow");

        // Result Y
        drawRect(svg, 300, 40, 25, 180, "vector-gold", "Y");
        drawText(svg, 312, 130, "Y", "text-label text-bold");

    } else if (step === 2) {
        exp.innerHTML = "<strong>Step 2: Reverse Vector to Convolve</strong><br>By reversing the vector, we transform the correlation problem into a linear convolution.";

        // Signal vector v
        drawRect(svg, 50, 40, 25, 180, "vector", "v (N)");
        drawText(svg, 62, 130, "v", "text-label");

        // Convolution operator symbol
        drawText(svg, 120, 130, "*", "text-label text-bold", 22);

        // Reversed Vector X_rev
        drawRect(svg, 170, 40, 25, 180, "vector-active", "X_rev");
        drawText(svg, 182, 120, "X", "text-label text-bold");
        drawText(svg, 182, 140, "rev", "text-label text-bold");
        
        // Arrow to FFT
        drawArrow(svg, 220, 130, 275, 130, "arrow");
        drawText(svg, 247, 115, "Conv Theorem", "text-label", 10);
        
        // FFT Box
        drawRect(svg, 290, 80, 130, 100, "box box-active", "");
        drawText(svg, 355, 120, "FFT Domain", "text-label text-bold");
        drawText(svg, 355, 140, "F(v) · F(X_rev)", "text-label hl-accent");

    } else if (step === 3) {
        exp.innerHTML = "<strong>Step 3: Fast Fourier Transform (FFT) Convolution</strong><br>We compute the FFT of the signal and reversed vector, multiply them in the frequency domain, and use the Inverse FFT. No matrix is ever created.";

        // FFT boxes
        drawRect(svg, 50, 60, 90, 50, "vector-active", "FFT(v)");
        drawText(svg, 95, 90, "FFT(v)", "text-label");

        drawText(svg, 175, 90, "·", "text-label text-bold", 24);

        drawRect(svg, 210, 60, 90, 50, "vector-active", "FFT(X_rev)");
        drawText(svg, 255, 90, "FFT(X_rev)", "text-label");

        drawArrow(svg, 145, 90, 165, 90, "arrow");
        drawArrow(svg, 210, 90, 190, 90, "arrow");
        
        // Pointwise product to IFFT
        drawArrow(svg, 175, 110, 175, 160, "arrow");
        
        drawRect(svg, 110, 170, 130, 50, "box box-active", "IFFT");
        drawText(svg, 175, 200, "Inverse FFT", "text-label text-bold");

        // Result Y_full
        drawArrow(svg, 245, 195, 305, 195, "arrow");
        drawRect(svg, 320, 40, 25, 220, "vector-gold", "Y_full (N+L)");
        drawText(svg, 332, 150, "Y_full", "text-label text-bold");

    } else if (step === 4) {
        exp.innerHTML = "<strong>Step 4: Trim for the Exact Output</strong><br>We slice out the transient edge segments to get the exact matrix product. This gives the identical output, but calculated much faster.";

        // Result Y_full
        drawRect(svg, 80, 40, 25, 220, "vector", "Y_full");
        drawText(svg, 92, 150, "Y_full", "text-label");

        // Trimming box indicator
        drawRect(svg, 76, 100, 33, 120, "box box-active", "");
        drawText(svg, 140, 160, "Slice [L-1 : L-1+Row]", "text-label hl-accent", 11);
        drawArrow(svg, 190, 160, 250, 160, "arrow");

        // Final Y
        drawRect(svg, 280, 100, 25, 120, "vector-gold", "Y");
        drawText(svg, 292, 160, "Y", "text-label text-bold");

        // Verification banner
        drawRect(svg, 340, 110, 120, 80, "box", "");
        drawText(svg, 400, 140, "No boundary errors", "text-label", 10);
        drawText(svg, 400, 160, "Equivalence: 10^-12", "text-label hl-accent", 10);
    }
    
    renderElementMath(exp);
}

// ----------------------------------------------------
// 2. RANDOMIZED SVD DIAGRAM (SLIDE 5)
// ----------------------------------------------------
let rsvdStep = 0;
const maxRSVDSteps = 5;

function resetRSVD() {
    rsvdStep = 0;
    document.getElementById('exp-rsvd').textContent = "Step 0: We begin with an implicit matrix M (N x L) and a random Gaussian sketch matrix Omega (L x K) where K=60.";
}

function nextRSVDStep() {
    if (rsvdStep < maxRSVDSteps) {
        rsvdStep++;
        drawRSVDStep(rsvdStep);
    }
}

function prevRSVDStep() {
    if (rsvdStep > 0) {
        rsvdStep--;
        drawRSVDStep(rsvdStep);
    }
}

function drawRSVDStep(step) {
    const svg = document.getElementById('svg-rsvd');
    svg.innerHTML = ''; // Clear SVG
    
    const style = document.createElementNS('http://www.w3.org/2000/svg', 'style');
    style.textContent = `
        .box-r { fill: #0f132a; stroke: #94A3B8; stroke-width: 1.5; fill-opacity: 0.8; transition: all 0.5s; }
        .box-r-active { stroke: #06B6D4; stroke-width: 2.5; fill: rgba(6, 182, 212, 0.15); }
        .box-r-gold { stroke: #DCA73C; stroke-width: 2; fill: rgba(220, 167, 60, 0.1); }
        .arrow-r { stroke: #94A3B8; stroke-dasharray: 2 2; stroke-width: 1.5; fill: none; marker-end: url(#arrowhead-r); transition: all 0.5s; }
        .text-label-r { font-family: 'Inter', sans-serif; font-size: 11px; fill: #F8FAFC; text-anchor: middle; }
        .text-bold-r { font-weight: bold; }
    `;
    svg.appendChild(style);

    const defs = document.createElementNS('http://www.w3.org/2000/svg', 'defs');
    const marker = document.createElementNS('http://www.w3.org/2000/svg', 'marker');
    marker.setAttribute('id', 'arrowhead-r');
    marker.setAttribute('viewBox', '0 0 10 10');
    marker.setAttribute('refX', '5');
    marker.setAttribute('refY', '5');
    marker.setAttribute('markerWidth', '6');
    marker.setAttribute('markerHeight', '6');
    marker.setAttribute('orient', 'auto-start-reverse');
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', 'M 0 0 L 10 5 L 0 10 z');
    path.setAttribute('fill', '#94A3B8');
    marker.appendChild(path);
    defs.appendChild(marker);
    svg.appendChild(defs);

    const exp = document.getElementById('exp-rsvd');

    if (step === 0) {
        exp.innerHTML = "<strong>Step 0: Sketch Setup</strong><br>We initialize a small random test matrix $\\mathbf{\\Omega}$ targeting a compressed space of $K=60$ components instead of all dimensions.";
        
        // Matrix M (Implicit)
        drawRect(svg, 40, 50, 100, 160, "box-r", "M (N x L)");
        drawText(svg, 90, 130, "Implicit M", "text-label-r text-bold-r");
        
        // Omega (Random Sketch)
        drawRect(svg, 170, 50, 50, 160, "box-r box-r-active", "Omega");
        drawText(svg, 195, 120, "Omega", "text-label-r text-bold-r");
        drawText(svg, 195, 140, "(L x K)", "text-label-r hl-accent");

        // Equals
        drawText(svg, 245, 130, "=", "text-label-r text-bold-r", 18);

        // Result Y placeholder
        drawRect(svg, 280, 50, 50, 160, "box-r", "Y");
        drawText(svg, 305, 130, "?", "text-label-r");

    } else if (step === 1) {
        exp.innerHTML = "<strong>Step 1: Compute Sketch Matrix</strong><br>We project our operator onto the random matrix to get a compressed sketch matrix $\\mathbf{Y}$ ($N \\times K$) using the fast FFT operator.";

        // Implicit M
        drawRect(svg, 40, 50, 100, 160, "box-r", "M");
        drawText(svg, 90, 130, "Implicit M", "text-label-r");

        // Omega
        drawRect(svg, 170, 50, 50, 160, "box-r", "Omega");
        drawText(svg, 195, 130, "Omega", "text-label-r");

        // Equals
        drawText(svg, 245, 130, "=", "text-label-r text-bold-r", 18);

        // Result Y active
        drawRect(svg, 280, 50, 50, 160, "box-r box-r-active", "Y");
        drawText(svg, 305, 120, "Y", "text-label-r text-bold-r");
        drawText(svg, 305, 140, "(N x K)", "text-label-r hl-accent");

    } else if (step === 2) {
        exp.innerHTML = "<strong>Step 2: Power Iterations (Refinement)</strong><br>We refine the sketch by running small iterations to amplify the key signal components and suppress noise.";

        // Sketch Y
        drawRect(svg, 50, 50, 50, 160, "box-r", "Y");
        drawText(svg, 75, 130, "Y", "text-label-r");

        // Loop arrow
        drawArrow(svg, 130, 90, 220, 90, "arrow-r");
        drawText(svg, 175, 80, "rmatvec (M.T)", "text-label-r", 10);
        
        drawArrow(svg, 220, 160, 130, 160, "arrow-r");
        drawText(svg, 175, 180, "matvec (M)", "text-label-r", 10);

        // Refined Y
        drawRect(svg, 260, 50, 50, 160, "box-r box-r-active", "Y_refined");
        drawText(svg, 285, 120, "Refined Y", "text-label-r text-bold-r");
        drawText(svg, 285, 140, "q = 2", "text-label-r hl-accent");

    } else if (step === 3) {
        exp.innerHTML = "<strong>Step 3: QR Orthonormalization</strong><br>We orthonormalize the sketch to form a clean coordinate basis $\\mathbf{Q}$ ($N \\times K$) for our compressed space.";

        // Refined Y
        drawRect(svg, 50, 50, 50, 160, "box-r", "Y");
        drawText(svg, 75, 130, "Y", "text-label-r");

        // Arrow
        drawArrow(svg, 120, 130, 180, 130, "arrow-r");
        drawText(svg, 150, 115, "QR", "text-label-r text-bold-r");

        // Q Matrix
        drawRect(svg, 210, 50, 50, 160, "box-r box-r-active", "Q");
        drawText(svg, 235, 120, "Q", "text-label-r text-bold-r");
        drawText(svg, 235, 140, "Ortho Basis", "text-label-r hl-accent");

        // R Matrix
        drawRect(svg, 285, 50, 50, 50, "box-r", "R");
        drawText(svg, 310, 80, "R (KxK)", "text-label-r");

    } else if (step === 4) {
        exp.innerHTML = "<strong>Step 4: Low-Rank Projection & Small SVD</strong><br>We project the operator into our small basis to form a tiny matrix $\\mathbf{B}^T$ and run standard SVD on it. SVD is extremely fast on this small size.";

        // M^T (implicit) and Q
        drawText(svg, 80, 130, "M^T * Q", "text-label-r text-bold-r", 14);
        drawArrow(svg, 140, 130, 200, 130, "arrow-r");

        // B Matrix
        drawRect(svg, 220, 50, 50, 100, "box-r box-r-active", "BT");
        drawText(svg, 245, 90, "BT", "text-label-r text-bold-r");
        drawText(svg, 245, 110, "(L x K)", "text-label-r hl-accent");

        // Small SVD arrow
        drawArrow(svg, 280, 100, 320, 100, "arrow-r");
        drawText(svg, 300, 85, "SVD", "text-label-r", 10);

        // Decomposed components
        drawRect(svg, 340, 50, 30, 100, "box-r-gold", "U_B");
        drawText(svg, 355, 100, "UB", "text-label-r");

        drawRect(svg, 385, 50, 30, 30, "box-r-gold", "S_B");
        drawText(svg, 400, 70, "SB", "text-label-r");

        drawRect(svg, 430, 50, 30, 30, "box-r-gold", "VB");
        drawText(svg, 445, 70, "VB", "text-label-r");

    } else if (step === 5) {
        exp.innerHTML = "<strong>Step 5: Component Reconstruction</strong><br>We reconstruct the final signal components from the small SVD. We successfully decompose the signal without ever building a large matrix!";

        // Final U
        drawRect(svg, 60, 50, 50, 160, "box-r-gold", "U");
        drawText(svg, 85, 120, "U", "text-label-r text-bold-r");
        drawText(svg, 85, 140, "Q * V_B^T", "text-label-r hl-accent");

        // Final S
        drawRect(svg, 150, 50, 50, 50, "box-r-gold", "S");
        drawText(svg, 175, 80, "S = S_B", "text-label-r text-bold-r");

        // Final V
        drawRect(svg, 240, 50, 50, 100, "box-r-gold", "V");
        drawText(svg, 265, 90, "V = U_B", "text-label-r text-bold-r");

        // Complexity Summary card
        drawRect(svg, 330, 60, 130, 130, "box-r box-r-active", "");
        drawText(svg, 395, 90, "SVD Complexity", "text-label-r text-bold-r");
        drawText(svg, 395, 120, "Standard: O(NL^2)", "text-label-r hl-red");
        drawText(svg, 395, 150, "FastSSD: O(K N log N)", "text-label-r hl-accent");
    }
    
    renderElementMath(exp);
}

// ----------------------------------------------------
// 3. NOISE DIVERGENCE CHART (SLIDE 7)
// ----------------------------------------------------
function drawNoiseChart() {
    const svg = document.getElementById('svg-noise');
    svg.innerHTML = '';
    
    // Simple line chart using SVG paths
    const width = 480;
    const height = 300;
    
    const style = document.createElementNS('http://www.w3.org/2000/svg', 'style');
    style.textContent = `
        .axis { stroke: #94A3B8; stroke-width: 1.5; }
        .grid-line { stroke: rgba(255,255,255,0.05); stroke-width: 1; }
        .line-fast { stroke: #06B6D4; stroke-width: 3; fill: none; }
        .line-std { stroke: #EF4444; stroke-width: 2; fill: none; stroke-dasharray: 4 4; }
        .chart-text { font-family: 'Inter', sans-serif; font-size: 10px; fill: #94A3B8; }
        .chart-title { font-family: 'Outfit', sans-serif; font-size: 12px; fill: #F8FAFC; font-weight: bold; }
    `;
    svg.appendChild(style);

    // Title
    drawText(svg, 240, 20, "Ground-Truth Correlation under Noise", "chart-title", 12, "middle");

    // Grid & Axis
    // X-axis: 40dB to -10dB (mapping left to right)
    // Y-axis: 0.5 to 1.0 correlation
    const leftMargin = 50;
    const rightMargin = 400;
    const topMargin = 50;
    const bottomMargin = 240;

    // Draw grid lines
    for (let y = topMargin; y <= bottomMargin; y += 38) {
        drawLine(svg, leftMargin, y, rightMargin, y, "grid-line");
        const val = (1.0 - ((y - topMargin) / (bottomMargin - topMargin)) * 0.5).toFixed(2);
        drawText(svg, leftMargin - 10, y + 4, val, "chart-text", 9, "end");
    }

    const snrLabels = ["40", "30", "20", "15", "10", "5", "0", "-5", "-10"];
    const xStep = (rightMargin - leftMargin) / (snrLabels.length - 1);
    
    snrLabels.forEach((label, idx) => {
        const x = leftMargin + idx * xStep;
        drawLine(svg, x, topMargin, x, bottomMargin, "grid-line");
        drawText(svg, x, bottomMargin + 15, label, "chart-text", 9, "middle");
    });

    // Axis lines
    drawLine(svg, leftMargin, bottomMargin, rightMargin, bottomMargin, "axis");
    drawLine(svg, leftMargin, topMargin, leftMargin, bottomMargin, "axis");

    // Axis labels
    drawText(svg, 225, bottomMargin + 35, "Signal-to-Noise Ratio (dB)", "chart-text", 10, "middle");
    
    // Plot lines
    // Standard SSD correlation: starts high, drops off steeply under 15dB
    // FastSSD correlation: starts high, drops off less steeply (denoising effect)
    
    let pathStd = `M ${leftMargin} ${topMargin}`; // 40dB -> 1.0
    let pathFast = `M ${leftMargin} ${topMargin}`;
    
    // Simulated path curves
    const stdYs = [topMargin, topMargin, topMargin+2, topMargin+5, topMargin+15, topMargin+38, topMargin+80, topMargin+135, topMargin+170];
    const fastYs = [topMargin, topMargin, topMargin+2, topMargin+5, topMargin+12, topMargin+28, topMargin+55, topMargin+90, topMargin+115];

    for (let i = 1; i < snrLabels.length; i++) {
        const x = leftMargin + i * xStep;
        pathStd += ` L ${x} ${stdYs[i]}`;
        pathFast += ` L ${x} ${fastYs[i]}`;
    }

    const pathStdEl = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    pathStdEl.setAttribute('d', pathStd);
    pathStdEl.setAttribute('class', 'line-std');
    svg.appendChild(pathStdEl);

    const pathFastEl = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    pathFastEl.setAttribute('d', pathFast);
    pathFastEl.setAttribute('class', 'line-fast');
    svg.appendChild(pathFastEl);

    // Legend
    drawRect(svg, 280, 55, 110, 45, "box-r", "");
    drawLine(svg, 290, 70, 310, 70, "line-fast");
    drawText(svg, 320, 73, "FastSSD (rSVD)", "chart-text", 9, "start");
    drawLine(svg, 290, 85, 310, 85, "line-std");
    drawText(svg, 320, 88, "Standard SSD", "chart-text", 9, "start");
}

// ----------------------------------------------------
// 4. SCALABILITY & COMPLEXITY CHART (SLIDE 8)
// ----------------------------------------------------
function drawScalingChart() {
    const svg = document.getElementById('svg-scaling');
    svg.innerHTML = '';
    
    const width = 480;
    const height = 300;
    
    const style = document.createElementNS('http://www.w3.org/2000/svg', 'style');
    style.textContent = `
        .axis { stroke: #94A3B8; stroke-width: 1.5; }
        .grid-line { stroke: rgba(255,255,255,0.05); stroke-width: 1; }
        .line-n3 { stroke: #EF4444; stroke-width: 2.5; fill: none; }
        .line-nlogn { stroke: #06B6D4; stroke-width: 3; fill: none; }
        .line-std-limit { stroke: #EF4444; stroke-width: 1.5; stroke-dasharray: 4 4; }
        .chart-text { font-family: 'Inter', sans-serif; font-size: 10px; fill: #94A3B8; }
        .chart-title { font-family: 'Outfit', sans-serif; font-size: 12px; fill: #F8FAFC; font-weight: bold; }
    `;
    svg.appendChild(style);

    // Title
    drawText(svg, 240, 20, "Computational Execution Scaling (Time vs N)", "chart-title", 12, "middle");

    const leftMargin = 55;
    const rightMargin = 420;
    const topMargin = 50;
    const bottomMargin = 230;

    // Draw grid lines
    for (let y = topMargin; y <= bottomMargin; y += 45) {
        drawLine(svg, leftMargin, y, rightMargin, y, "grid-line");
    }

    const nLabels = ["1k", "2k", "5k", "10k", "15k", "20k"];
    const xStep = (rightMargin - leftMargin) / (nLabels.length - 1);
    
    snrLabels = null; // Prevent variable collision if any
    nLabels.forEach((label, idx) => {
        const x = leftMargin + idx * xStep;
        drawLine(svg, x, topMargin, x, bottomMargin, "grid-line");
        drawText(svg, x, bottomMargin + 15, label, "chart-text", 9, "middle");
    });

    // Axis lines
    drawLine(svg, leftMargin, bottomMargin, rightMargin, bottomMargin, "axis");
    drawLine(svg, leftMargin, topMargin, leftMargin, bottomMargin, "axis");

    // Axis labels
    drawText(svg, 240, bottomMargin + 35, "Signal Length (N samples)", "chart-text", 10, "middle");
    drawText(svg, leftMargin - 15, topMargin - 10, "Runtime (sec)", "chart-text", 9, "middle");

    // Standard SSD: O(N^3) complexity curve (stops at 5k due to memory/time exhaustion)
    let pathStd = `M ${leftMargin} ${bottomMargin - 5}`;
    const stdCurve = [
        bottomMargin - 5,
        bottomMargin - 45,
        topMargin + 15
    ];
    for (let i = 1; i <= 2; i++) {
        const x = leftMargin + i * xStep;
        pathStd += ` L ${x} ${stdCurve[i]}`;
    }

    // FastSSD: O(N log N) complexity curve (runs all the way to 20k)
    let pathFast = `M ${leftMargin} ${bottomMargin - 2}`;
    const fastCurve = [
        bottomMargin - 3,
        bottomMargin - 8,
        bottomMargin - 20,
        bottomMargin - 45,
        bottomMargin - 72,
        bottomMargin - 105
    ];
    for (let i = 1; i < nLabels.length; i++) {
        const x = leftMargin + i * xStep;
        pathFast += ` L ${x} ${fastCurve[i]}`;
    }

    const pathStdEl = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    pathStdEl.setAttribute('d', pathStd);
    pathStdEl.setAttribute('class', 'line-n3');
    svg.appendChild(pathStdEl);

    const pathFastEl = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    pathFastEl.setAttribute('d', pathFast);
    pathFastEl.setAttribute('class', 'line-nlogn');
    svg.appendChild(pathFastEl);

    // Draw memory boundary line at 5k (index 2)
    const boundaryX = leftMargin + 2 * xStep;
    drawLine(svg, boundaryX, topMargin + 10, boundaryX, bottomMargin, "line-std-limit");

    // Annotations
    drawText(svg, boundaryX + 8, topMargin + 20, "Memory Limit (Fails > 5k)", "chart-text hl-red", 9, "start");
    drawText(svg, 330, bottomMargin - 120, "FastSSD: O(N log N)", "chart-text hl-accent", 10, "start");
}

// ----------------------------------------------------
// SVG SHAPES DRAWING HELPERS
// ----------------------------------------------------
function drawRect(parent, x, y, w, h, className, titleText) {
    const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    rect.setAttribute('x', x);
    rect.setAttribute('y', y);
    rect.setAttribute('width', w);
    rect.setAttribute('height', h);
    rect.setAttribute('rx', '8');
    rect.setAttribute('ry', '8');
    rect.setAttribute('class', className + ' fade-in');
    
    if (titleText) {
        const title = document.createElementNS('http://www.w3.org/2000/svg', 'title');
        title.textContent = titleText;
        rect.appendChild(title);
    }
    
    parent.appendChild(rect);
}

function drawText(parent, x, y, text, className, fontSize = 11, anchor = "middle") {
    // Support multi-line splitting
    const lines = text.split('\n');
    lines.forEach((line, index) => {
        const textEl = document.createElementNS('http://www.w3.org/2000/svg', 'text');
        textEl.setAttribute('x', x);
        textEl.setAttribute('y', y + (index * (fontSize + 4)));
        textEl.setAttribute('class', className + ' fade-in');
        textEl.setAttribute('font-size', fontSize);
        textEl.setAttribute('text-anchor', anchor);
        textEl.textContent = line;
        parent.appendChild(textEl);
    });
}

function drawArrow(parent, x1, y1, x2, y2, className) {
    const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    line.setAttribute('x1', x1);
    line.setAttribute('y1', y1);
    line.setAttribute('x2', x2);
    line.setAttribute('y2', y2);
    line.setAttribute('class', className + ' fade-in');
    parent.appendChild(line);
}

function drawLine(parent, x1, y1, x2, y2, className) {
    const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    line.setAttribute('x1', x1);
    line.setAttribute('y1', y1);
    line.setAttribute('x2', x2);
    line.setAttribute('y2', y2);
    line.setAttribute('class', className);
    parent.appendChild(line);
}

function drawBrace(parent, x1, y1, x2, y2, text) {
    // Draws a minimal vertical curly brace or marker
    const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    g.setAttribute('class', 'fade-in');
    
    const line = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    const pathData = `M ${x1} ${y1} L ${x1+10} ${y1} L ${x1+10} ${y2} L ${x2} ${y2}`;
    line.setAttribute('d', pathData);
    line.setAttribute('stroke', '#94A3B8');
    line.setAttribute('stroke-width', '1.5');
    line.setAttribute('fill', 'none');
    g.appendChild(line);
    
    const midY = (y1 + y2) / 2;
    drawText(g, x1 + 15, midY + 4, text, "chart-text", 9, "start");
    
    parent.appendChild(g);
}

// Global math re-rendering helper for dynamic text boxes
function renderElementMath(elem) {
    if (window.renderMathInElement && elem) {
        window.renderMathInElement(elem, {
            delimiters: [
                {left: '$$', right: '$$', display: true},
                {left: '$', right: '$', display: false},
                {left: '\\(', right: '\\)', display: false},
                {left: '\\[', right: '\\]', display: true}
            ],
            throwOnError: false
        });
    }
}
