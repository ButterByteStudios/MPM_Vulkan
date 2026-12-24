const mat2 I = mat2(1.0);

// https://scicomp.stackexchange.com/a/18766
void svd(mat2 A, out mat2 U, out vec2 s, out mat2 V) 
{
    s[0] = 0.5 * (length(vec2(A[0][0] - A[1][1], A[1][0] + A[0][1])) + length(vec2(A[0][0] + A[1][1], A[1][0] - A[0][1])));
    s[1] = abs(determinant(A)) / s[0];
    V[0][1] = (s[0] > s[1]) ? sin((atan(2 * (A[0][0] * A[1][0] + A[0][1] * A[1][1]), A[0][0] * A[0][0] - A[1][0] * A[1][0] + A[0][1] * A[0][1] - A[1][1] * A[1][1])) / 2) : 0;
    V[0][0] = sqrt(1 - V[0][1] * V[0][1]);
    V[1][0] = -V[0][1];
    V[1][1] = V[0][0];
    U[0][0] = (s[0] != 0) ? (A[0][0] * V[0][0] + A[1][0] * V[0][1]) / s[0] : 1;
    U[0][1] = (s[0] != 0) ? (A[0][1] * V[0][0] + A[1][1] * V[0][1]) / s[0] : 0;
    U[1][0] = (s[1] != 0) ? (A[0][0] * V[1][0] + A[1][0] * V[1][1]) / s[1] : -U[0][1];
    U[1][1] = (s[1] != 0) ? (A[0][1] * V[1][0] + A[1][1] * V[1][1]) / s[1] : U[0][0];
}

bool polarDecompose2x2(
    mat2 F,
    out mat2 R,
    out mat2 S
) {
    // GLSL mat2 indexing: F[column][row]
    float a = F[0][0];
    float c = F[0][1];
    float b = F[1][0];
    float d = F[1][1];

    // Scale first to avoid overflow in subsequent calculations.
    float scale = max(
        max(abs(a), abs(b)),
        max(abs(c), abs(d))
    );

    if (scale == 0.0) {
        R = mat2(1.0);
        S = mat2(0.0);
        return false;
    }

    float ia = a / scale;
    float ib = b / scale;
    float ic = c / scale;
    float id = d / scale;

    // Reject inverted configurations.
    float detF = ia * id - ib * ic;

    if (detF <= 0.0) {
        R = mat2(1.0);
        S = F;
        return false;
    }

    // Analytical 2D polar rotation.
    float x = ia + id;
    float y = ic - ib;

    // Stable normalization.
    float m = max(abs(x), abs(y));

    if (m == 0.0) {
        R = mat2(1.0);
        S = F;
        return false;
    }

    x /= m;
    y /= m;

    float invLen = inversesqrt(x * x + y * y);

    float co = x * invLen;
    float si = y * invLen;

    R = mat2(
        vec2(co, si),
        vec2(-si, co)
    );

    // Right stretch: S = transpose(R) * F
    S = transpose(R) * F;

    return true;
}

mat2 matrixExpOld(mat2 A)
{
    float m = 0.5 * (A[0][0] + A[1][1]);

    mat2 B = A - m * mat2(1.0);

    float delta2 = 0.25 * (A[0][0] - A[1][1]) *
                           (A[0][0] - A[1][1])
                   + A[1][0] * A[0][1];

    float e = exp(m);

    if (delta2 > 0.0)
    {
        float d = sqrt(delta2);
        return e * (cosh(d) * mat2(1.0) + (sinh(d) / d) * B);
    }
    else if (delta2 < 0.0)
    {
        float w = sqrt(-delta2);
        return e * (cos(w) * mat2(1.0) + (sin(w) / w) * B);
    }
    else
    {
        return e * (mat2(1.0) + B);
    }
}

mat2 matrixExp(mat2 L)
{
    // Dimensionless incremental velocity gradient X = dt * L.
    float x00 = L[0][0];
    float x10 = L[0][1];
    float x01 = L[1][0];
    float x11 = L[1][1];

    // Scalar and traceless components.
    float q = 0.5 * (x00 + x11);
    float h = 0.5 * (x00 - x11);

    // Cayley-Hamilton invariant.
    float t = fma(h, h, x01 * x10);

    float C, S;

    if (abs(t) < 0.1)
    {
        // Small-increment polynomial.
        C = fma(t,
                fma(t,
                    fma(t, 1.0 / 720.0, 1.0 / 24.0),
                    0.5),
                1.0);

        S = fma(t,
                fma(t,
                    fma(t, 1.0 / 5040.0, 1.0 / 120.0),
                    1.0 / 6.0),
                1.0);
    }
    else if (t > 0.0)
    {
        float d = sqrt(t);
        C = cosh(d);
        S = sinh(d) / d;
    }
    else
    {
        float w = sqrt(-t);
        C = cos(w);
        S = sin(w) / w;
    }

    float e = exp(q);

    float alpha = e * C;
    float beta  = e * S;

    // GLSL mat2 constructor is column-major.
    return mat2(
        alpha + beta * h, beta * x10,
        beta * x01,       alpha - beta * h
    );
}

mat2 neoHookean(
    mat2 F, 
    float rho,
    float lambda, 
    float mu,
    out float waveSpeed)
{
    waveSpeed = sqrt((lambda + 2.0 * mu) / rho);
	float J = determinant(F);
	mat2 F_T = transpose(F);
	return mu * (F * F_T - mat2(1.0)) + (lambda * log(J)) * mat2(1.0);	
}

void nonAssociativeCamClay(
    inout mat2 Fe_trial,
    float rho,
    float k,
    float mu,
    float beta,
    float M,
    float xi,
    inout float alpha,
    out mat2 tau,
    out float waveSpeed
)
{
    waveSpeed = sqrt((k + 1.33333333333 * mu) / rho);

	mat2 U, V;
    vec2 sigma;

    svd(Fe_trial, U, sigma, V);
	float p0 = k * (0.00001 + sinh(xi * max(-alpha, 0)));

	// Calculating trial values
	float Je_tr = sigma[0] * sigma[1];
	vec2 sigmaSqr = sigma * sigma;
	float sigmaSqr_trace = (sigmaSqr[0] + sigmaSqr[1]) * 0.5;

	vec2 s_tr = (mu / Je_tr) * (sigmaSqr - sigmaSqr_trace);
	float p_tr = -0.5 * k * (Je_tr * Je_tr - 1.0);

    // Case 1: Project to max tip of the YS
    if (p_tr > p0)
    {
        float Je_new = sqrt(1.0 - 2.0 * p0 / k);

        alpha += log(Je_tr / Je_new);

        float sigma_components = sqrt(Je_new);

        Fe_trial = U * sigma_components * transpose(V);

        tau = -p0 * I; // p_tr gets projected to p0 and the deviatoric part of the matrix sigma is a null matrix

        return;
    }

    // Case 2: Project to min tip of the YS
    if (p_tr < -beta * p0)
    {
        float Je_new = sqrt(1.0 + 2.0 * beta * p0 / k);

        alpha += log(Je_tr / Je_new);

        float sigma_components = sqrt(Je_new);

        Fe_trial = U * sigma_components * transpose(V);

        tau = beta * p0 * I;

        return;
    }

    // Yield test before case 3
	float sqr_s_norm = dot(s_tr, s_tr);
	float s_norm = sqrt(sqr_s_norm);

    float yield =
        (1.0 + 2.0 * beta) * 2.0 * sqr_s_norm + M * M * (p_tr + beta * p0) * (p_tr - p0);

    if (yield < 0.0001) // Inside ys
    {
        tau = U * mat2(s_tr[0] - p_tr, 0.0, 0.0, s_tr[1] - p_tr) * transpose(U);

        return;
    }

    // Case 3: Hardening routine
    if (p0 > 0.0001 &&
        p_tr < p0 - 0.0001 &&
        p_tr > -beta * p0 + 0.0001)
    {
        float pc = 0.5 * (1.0 - beta) * p0;
		float q_tr = sqrt(2.0) * s_norm;

        float dx = pc - p_tr;
        float dy = -q_tr;

        float len = sqrt(dx * dx + dy * dy);

        float Dp = dx / len;
        float Dq = dy / len;

        float A = M * M * Dp * Dp + (1.0 + 2.0 * beta) * Dq * Dq;

        float B = M * M * Dp * (2.0 * pc - p0 + beta * p0);

        float C = M * M * (pc + beta * p0) * (pc - p0);

        float root_discriminant = sqrt(B * B - 4.0 * A * C);

        float l1 = (-B + root_discriminant) / (2.0 * A);
        float l2 = (-B - root_discriminant) / (2.0 * A);

        float p1 = pc + l1 * Dp;
        float p2 = pc + l2 * Dp;

        float px = ((p_tr - pc) * (p1 - pc) > 0.0) ? p1 : p2;

        float Je_cross = sqrt(1.0 - 2.0 * px / k);

        if (Je_cross > 0.0001)
        {
            alpha += log(Je_tr / Je_cross);
        }
    }

    // Case 3: Yield Surface projection
    vec2 be_new = sqrt((-M * M * (p_tr + beta * p0) * (p_tr - p0)) / (2 + 4 * beta)) * (Je_tr / mu) * (s_tr / s_norm) + sigmaSqr_trace;

	mat2 sigma_new = mat2(sqrt(be_new[0]), 0, 0, sqrt(be_new[1]));
	// Reconstruct elastic deformation gradient
	Fe_trial = U * sigma_new * transpose(V);

	float be_trace = 0.5 * (be_new[0] + be_new[1]);
	vec2 s_new = (mu / Je_tr) * (be_new - be_trace);
	tau = U * mat2(s_new[0] - p_tr, 0.0, 0.0, s_new[1] - p_tr) * transpose(U);
}


void druckerPrager(
    inout mat2 Fe_trial,
    float rho,
    float lambda,
    float mu,
    float h_0,
    float h_1,
    float h_2,
    float h_3,
    inout float alpha,
    out mat2 tau,
    out float waveSpeed)
{
    waveSpeed = sqrt((lambda + 2.0 * mu) / rho);

	mat2 U, V;
    vec2 sigma;

    svd(Fe_trial, U, sigma, V);

    vec2 eps = log(sigma);
    float eps_trace = eps[0] + eps[1];
    vec2 eps_dev = eps_trace * -0.5 + eps;
    float eps_dev_norm = length(eps_dev);

    float friction_angle = fma((fma(h_1, alpha, -h_3)), exp(-h_2 * alpha), h_0);
    float hardening = sqrt(2.0 / 3.0) * (2.0 * sin(friction_angle) / (3.0 - sin(friction_angle)));

    // Plastic deformation
    float yield = eps_dev_norm + (lambda / mu + 1) * eps_trace * hardening;

    // No plastic deformation, so inside of the yield surface
    if (yield <= 0.0)
    {
        // Delta alpha = 0
        // In the yield surface, so no Fe projection needed
        vec2 tau_principle = 2.0 * mu * eps + lambda * eps_trace;
        tau = U * mat2(tau_principle[0], 0, 0, tau_principle[1]) * transpose(U);
        return;
    }


    // If only strain stress, project to the tip
    if (eps_trace > 0 || eps_dev_norm == 0)
    {
        // Assume no tensile strength
        Fe_trial = U * transpose(V);

        // Delta alpha = length(eps)
        alpha += length(eps);

        tau = mat2(0.0);
        return;
    }

    vec2 H = eps - yield * eps_dev / eps_dev_norm;
    vec2 sigma_new = exp(H);


    alpha += yield;
    Fe_trial = U * mat2(sigma_new[0], 0, 0, sigma_new[1]) * transpose(V);

    float H_trace = H[0] + H[1];
    vec2 tau_principle = 2.0 * mu * H + lambda * H_trace;
    tau = U * mat2(tau_principle[0], 0, 0, tau_principle[1]) * transpose(U);
}

void vonMisesProject(
    inout mat2 Fe_trial,
    float rho,
    float k,
    float mu,
    float tau_y,
    out mat2 tau,
    out float waveSpeed
)
{
    waveSpeed = sqrt((k + 1.33333333333 * mu) / rho);

    mat2 U, V;
    vec2 sigma;

    svd(Fe_trial, U, sigma, V);

    float Je_tr = sigma.x * sigma.y;

    vec2 sigmaSqr = sigma * sigma;

    float trace_b = sigmaSqr.x + sigmaSqr.y;
    float sigmaSqr_trace = 0.5 * trace_b;

    // Trial deviatoric Kirchhoff stress
    vec2 s_tr = (mu / Je_tr)
              * (sigmaSqr - sigmaSqr_trace);

    float s_norm = length(s_tr);

    // Volumetric pressure
    float p_tr = -0.5 * k * (Je_tr * Je_tr - 1.0);

    float r_y = tau_y / sqrt(2.0);

    // Elastic case
    if (s_norm <= r_y)
    {
        tau = U * mat2(
            s_tr.x - p_tr, 0.0,
            0.0, s_tr.y - p_tr
        ) * transpose(U);

        return;
    }

    float delta_gamma =
        (s_norm - r_y) /
        ((mu / Je_tr) * trace_b);

    vec2 be_new =
        sigmaSqr -
        delta_gamma * trace_b * (s_tr / s_norm);

    // Reconstruct corrected elastic deformation gradient
    vec2 sigma_new = sqrt(be_new);

    mat2 Sigma_new = mat2(
        sigma_new.x, 0.0,
        0.0, sigma_new.y
    );

    Fe_trial = U * Sigma_new * transpose(V);

    // Calculate updated deviatoric Kirchhoff stress
    float be_trace = 0.5 * (be_new.x + be_new.y);

    vec2 s_new = (mu / Je_tr)
               * (be_new - be_trace);

    // Volumetric stress is unchanged because Je is preserved.
    tau = U * mat2(
        s_new.x - p_tr, 0.0,
        0.0, s_new.y - p_tr
    ) * transpose(U);
}

void taitEOS(
    float J,
    float rho,
    float k,
    float gamma,
    out mat2 tau,
    out float waveSpeed
)
{
    waveSpeed = sqrt(k * gamma / rho * pow(J, 1.0 - gamma));
    float pressure = k * (pow(J, -gamma) - 1.0);
    tau = J * -pressure * mat2(1.0);
}

void viscosity(
    mat2 C,
    float dynamicViscosity,
    inout mat2 tau
)
{
    float trace = 0.5 * (C[0][0] + C[1][1]);
    float avg = 0.5 * (C[1][0] + C[0][1]);
    mat2 D_dev = mat2(C[0][0] - trace, avg, avg, C[1][1] - trace);

    tau += 2.0 * dynamicViscosity * D_dev;
}

void snowPlasticity(
    inout mat2 F,
    float rho,
    inout float Jp,
    float theta_c,
    float theta_s,
    float mu,
    float lambda,
    float xi,
    out mat2 tau,
    out float waveSpeed
)
{
    mat2 U;
    vec2 sig;
    mat2 V;
    svd(F,  U, sig, V);

    sig = clamp(sig, 1.0 - theta_c, 1.0 + theta_s);

    // Plasticity
    float oldJ = determinant(F);
    F = U * mat2(sig.x, 0.0, 0.0, sig.y) * transpose(V);
    float J = determinant(F);
    Jp *= oldJ / J;

    // Hardening
    mu = mu * exp(xi * (1.0 - Jp));
    lambda = lambda * exp(xi * (1.0 - Jp));

    waveSpeed = sqrt((lambda + 2.0 * mu) / rho);

    mat2 R;
    mat2 S;
    polarDecompose2x2(F, R, S);

    tau = 2.0 * mu * (F - R) * transpose(F) + lambda * J * (J - 1.0) * mat2(1.0);
}

void oldroysB(
    float J,
    float rho,
    inout mat2 bOB,
    mat2 E,
    mat2 C,
    float dt,
    float lambda,
    float mu,
    float muN,
    float invWi,
    out mat2 tau,
    out float waveSpeed
)
{
    waveSpeed = sqrt((lambda + 2.0 * mu) / rho);

    // Second order strang splitting for Oldroyd-B tensor
    float r = exp(-0.5 * dt * invWi);
    
    // 1. Half relaxation
    bOB = I + r * (bOB - I);

    // 2. Deformation
    bOB = E * bOB * transpose(E);

    // 3. Half relaxation
    bOB = I + r * (bOB - I);

    //bOB = bOB + dt * ((C * bOB + bOB * transpose(C)) + invWi * (mat2(1.0) - bOB));

    float JOB = sqrt(determinant(bOB));

    mat2 bE = (J / JOB) * bOB;

    tau = (mu * (bE - mat2(1.0)) + lambda * (J - 1) * mat2(1.0)) + (J * muN * 0.5) * (C + transpose(C));
}