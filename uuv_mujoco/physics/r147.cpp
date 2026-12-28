// Structure-of-arrays equivalent of r147.surface_integral. Only the independent
// panel sum is vectorized. No additional runtime threads or persistent state.
#include <algorithm>
#include <cmath>
#include <cstddef>

extern "C" void uuv_r147_facets_v3(const double *facets, std::size_t count, const double *v,
                                    double half_rho, double cd, double cf, double *result) {
    const double *x = facets, *y = x + count, *z = y + count;
    const double *nx = z + count, *ny = nx + count, *nz = ny + count, *area = nz + count;
    double fx = 0., fy = 0., fz = 0., tx = 0., ty = 0., tz = 0.;
    #pragma omp simd reduction(+:fx,fy,fz,tx,ty,tz)
    for (std::size_t i = 0; i < count; ++i) {
        const double rx = v[4]*z[i] - v[5]*y[i];
        const double ry = v[5]*x[i] - v[3]*z[i];
        const double rz = v[3]*y[i] - v[4]*x[i];
        const double a = v[0] + rx, b = v[1] + ry, c = v[2] + rz;
        const double s = a*nx[i] + b*ny[i] + c*nz[i];
        const double u = a - s*nx[i], w = b - s*ny[i], h = c - s*nz[i];
        const double speed = std::max(s, 0.);
        const double p = cd * speed * speed;
        const double shear = cf * std::sqrt(u*u + w*w + h*h);
        const double da = -half_rho * area[i];
        const double X = da * (p*nx[i] + shear*u);
        const double Y = da * (p*ny[i] + shear*w);
        const double Z = da * (p*nz[i] + shear*h);
        fx += X;
        fy += Y;
        fz += Z;
        tx += y[i]*Z - z[i]*Y;
        ty += z[i]*X - x[i]*Z;
        tz += x[i]*Y - y[i]*X;
    }
    result[0] = fx;
    result[1] = fy;
    result[2] = fz;
    result[3] = tx;
    result[4] = ty;
    result[5] = tz;
}
