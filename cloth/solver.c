#include <math.h>

/* SEWING. Walk every seam pair writing its midpoint back in place, then walk
 * every edge correcting its length against the positions just written.
 *
 * It is sequential on purpose. The sewing system is underdetermined: a
 * garment can slide and turn while still meeting every constraint, so a
 * parallel sweep settles in a different valid position. Order is part of
 * the answer. */
void presolve_sweep(double *pos,
                    const int *seams, const int *s_on, int n_seam,
                    const int *edges, const double *rest, const int *e_on,
                    int n_edge, int n_iter)
{
    for (int it = 0; it < n_iter; ++it) {
        for (int s = 0; s < n_seam; ++s) {
            if (!s_on[s]) continue;
            int a = seams[2 * s] * 3, b = seams[2 * s + 1] * 3;
            for (int k = 0; k < 3; ++k) {
                double mid = 0.5 * (pos[a + k] + pos[b + k]);
                pos[a + k] = mid;
                pos[b + k] = mid;
            }
        }
        for (int e = 0; e < n_edge; ++e) {
            if (!e_on[e]) continue;
            int i = edges[2 * e] * 3, j = edges[2 * e + 1] * 3;
            double dx = pos[j] - pos[i];
            double dy = pos[j + 1] - pos[i + 1];
            double dz = pos[j + 2] - pos[i + 2];
            double d = sqrt(dx * dx + dy * dy + dz * dz);
            if (d < 1e-9) continue;
            double corr = 0.5 * (d - rest[e]) / d;
            pos[i]     += corr * dx;  pos[j]     -= corr * dx;
            pos[i + 1] += corr * dy;  pos[j + 1] -= corr * dy;
            pos[i + 2] += corr * dz;  pos[j + 2] -= corr * dz;
        }
    }
}

/* Trilinear signed distance and normal from the baked body grid. */
static void sdf_sample(const float *grid, const float *nrm,
                       const double *lo, double cell, const int *dims,
                       const double *p, double *d_out, double *n_out)
{
    double f[3];
    int i[3];
    for (int k = 0; k < 3; ++k) {
        f[k] = (p[k] - lo[k]) / cell;
        i[k] = (int)floor(f[k]);
        if (i[k] < 0) i[k] = 0;
        if (i[k] > dims[k] - 2) i[k] = dims[k] - 2;
        f[k] -= i[k];
        if (f[k] < 0.0) f[k] = 0.0;
        if (f[k] > 1.0) f[k] = 1.0;
    }
    long sx = (long)dims[1] * dims[2], sy = dims[2];
    double d = 0.0, n0 = 0.0, n1 = 0.0, n2 = 0.0;
    for (int a = 0; a < 2; ++a) {
        double wa = a ? f[0] : 1.0 - f[0];
        for (int b = 0; b < 2; ++b) {
            double wb = wa * (b ? f[1] : 1.0 - f[1]);
            for (int c = 0; c < 2; ++c) {
                double w = wb * (c ? f[2] : 1.0 - f[2]);
                long idx = (long)(i[0] + a) * sx + (long)(i[1] + b) * sy + (i[2] + c);
                d += w * grid[idx];
                n0 += w * nrm[3 * idx];
                n1 += w * nrm[3 * idx + 1];
                n2 += w * nrm[3 * idx + 2];
            }
        }
    }
    double ln = sqrt(n0 * n0 + n1 * n1 + n2 * n2);
    if (ln < 1e-12) ln = 1.0;
    *d_out = d;
    n_out[0] = n0 / ln; n_out[1] = n1 / ln; n_out[2] = n2 / ln;
}

/* DRAPE. Gravity, length and bending constraints, body collision, a hard
 * strain limit and friction. gs selects Gauss-Seidel over Jacobi. */
void drape_run(double *x, double *v, const int *free_,
               int n,
               const int *edges, const double *rest, int n_edge,
               const int *bend, const double *brest, int n_bend,
               const float *grid, const float *nrm, const double *lo,
               double cell, const int *dims,
               int frames, int substeps, int it_per,
               double fps, double damp, double thick, double friction,
               double max_step, double bend_stiff, double max_vel,
               int collide_every, double max_stretch,

               const double *bstiff, int gs,
               double *p, double *acc, double *cnt)
{
    double dt = 1.0 / fps / substeps;
    for (int fr = 0; fr < frames; ++fr) {
        for (int ss = 0; ss < substeps; ++ss) {
            for (int i = 0; i < n; ++i) {
                if (!free_[i]) { for (int k=0;k<3;++k) p[3*i+k]=x[3*i+k]; continue; }
                v[3*i+1] = (v[3*i+1] - 980.0 * dt);
                for (int k = 0; k < 3; ++k) {
                    v[3*i+k] *= damp;
                    p[3*i+k] = x[3*i+k] + v[3*i+k] * dt;
                }
            }
            for (int it = 0; it < it_per; ++it) {

                /* Collision first, lengths second, so the flat pattern wins:
                 * cloth that is too small sits tight, it does not grow. */
                if (thick > 0.0 && (it % collide_every) == 0) {
                    for (int i = 0; i < n; ++i) {
                        if (!free_[i]) continue;
                        double d, nn[3];
                        sdf_sample(grid, nrm, lo, cell, dims, &p[3*i], &d, nn);
                        if (d < thick) {
                            double push = thick - d;
                            if (push > 0.3) push = 0.3;
                            for (int k = 0; k < 3; ++k) p[3*i+k] += push * nn[k];
                        }
                    }
                }
                for (int i = 0; i < 3*n; ++i) acc[i] = 0.0;
                for (int i = 0; i < n; ++i) cnt[i] = 0.0;
                if (gs) {

                    /* Under-relaxed: full corrections overshoot on vertices
                     * shared by many constraints. */
                    const double omega = 0.6;

                    for (int e = 0; e < n_edge; ++e) {
                        int i = edges[2*e], j = edges[2*e+1];
                        double wi = free_[i] ? 1.0 : 0.0, wj = free_[j] ? 1.0 : 0.0;
                        double wsum = wi + wj;
                        if (wsum < 1e-12) continue;
                        double dx = p[3*j]-p[3*i], dy = p[3*j+1]-p[3*i+1], dz = p[3*j+2]-p[3*i+2];
                        double L = sqrt(dx*dx+dy*dy+dz*dz);
                        if (L < 1e-9) continue;
                        double c = omega * (L - rest[e]) / L / wsum;
                        if (c*L > max_step) c = max_step / L;
                        if (c*L < -max_step) c = -max_step / L;
                        if (wi > 0) { p[3*i]+=wi*c*dx; p[3*i+1]+=wi*c*dy; p[3*i+2]+=wi*c*dz; }
                        if (wj > 0) { p[3*j]-=wj*c*dx; p[3*j+1]-=wj*c*dy; p[3*j+2]-=wj*c*dz; }
                    }
                    for (int e = 0; e < n_bend; ++e) {
                        int i = bend[2*e], j = bend[2*e+1];
                        double wi = free_[i] ? 1.0 : 0.0, wj = free_[j] ? 1.0 : 0.0;
                        double wsum = wi + wj;
                        if (wsum < 1e-12) continue;
                        double dx = p[3*j]-p[3*i], dy = p[3*j+1]-p[3*i+1], dz = p[3*j+2]-p[3*i+2];
                        double L = sqrt(dx*dx+dy*dy+dz*dz);
                        if (L < 1e-9) continue;
                        double ks = bend_stiff * (bstiff ? bstiff[e] : 1.0);
                        if (ks > 1.0) ks = 1.0;
                        double c = omega * ks * (L - brest[e]) / L / wsum;
                        if (c*L > max_step) c = max_step / L;
                        if (c*L < -max_step) c = -max_step / L;
                        if (wi > 0) { p[3*i]+=wi*c*dx; p[3*i+1]+=wi*c*dy; p[3*i+2]+=wi*c*dz; }
                        if (wj > 0) { p[3*j]-=wj*c*dx; p[3*j+1]-=wj*c*dy; p[3*j+2]-=wj*c*dz; }
                    }
                    continue;
                }
                for (int e = 0; e < n_edge; ++e) {
                    int i = edges[2*e], j = edges[2*e+1];
                    double dx = p[3*j]-p[3*i], dy = p[3*j+1]-p[3*i+1], dz = p[3*j+2]-p[3*i+2];
                    double L = sqrt(dx*dx+dy*dy+dz*dz);
                    if (L < 1e-9) continue;
                    double c = 0.5 * (L - rest[e]) / L;
                    acc[3*i]+=c*dx; acc[3*i+1]+=c*dy; acc[3*i+2]+=c*dz;
                    acc[3*j]-=c*dx; acc[3*j+1]-=c*dy; acc[3*j+2]-=c*dz;
                    cnt[i]+=1.0; cnt[j]+=1.0;
                }
                for (int e = 0; e < n_bend; ++e) {
                    int i = bend[2*e], j = bend[2*e+1];
                    double dx = p[3*j]-p[3*i], dy = p[3*j+1]-p[3*i+1], dz = p[3*j+2]-p[3*i+2];
                    double L = sqrt(dx*dx+dy*dy+dz*dz);
                    if (L < 1e-9) continue;
                    double ks = bend_stiff * (bstiff ? bstiff[e] : 1.0);
                    if (ks > 1.0) ks = 1.0;
                    double c = 0.5 * ks * (L - brest[e]) / L;
                    acc[3*i]+=c*dx; acc[3*i+1]+=c*dy; acc[3*i+2]+=c*dz;
                    acc[3*j]-=c*dx; acc[3*j+1]-=c*dy; acc[3*j+2]-=c*dz;
                    cnt[i]+=1.0; cnt[j]+=1.0;
                }
                for (int i = 0; i < n; ++i) {
                    if (!free_[i] || cnt[i] <= 0.0) continue;
                    double sx0=acc[3*i]/cnt[i], sy0=acc[3*i+1]/cnt[i], sz0=acc[3*i+2]/cnt[i];
                    double sl = sqrt(sx0*sx0+sy0*sy0+sz0*sz0);
                    if (sl > max_step) { double r = max_step/sl; sx0*=r; sy0*=r; sz0*=r; }
                    p[3*i]+=sx0; p[3*i+1]+=sy0; p[3*i+2]+=sz0;
                }
            }

            /* Strain limit and collision are alternated. Whichever runs last
             * alone undoes the other. */
            for (int outer = 0; outer < 25; ++outer) {
                int fixed_any = 0;
                for (int sl = 0; sl < 3; ++sl) {
                    int any = 0;
                    for (int e = 0; e < n_edge; ++e) {
                        int i = edges[2*e], j = edges[2*e+1];
                        double dx = p[3*j]-p[3*i], dy = p[3*j+1]-p[3*i+1], dz = p[3*j+2]-p[3*i+2];
                        double L = sqrt(dx*dx+dy*dy+dz*dz);
                        double lim = max_stretch * rest[e];
                        if (L <= lim || L < 1e-9) continue;
                        double c = 0.5 * (L - lim) / L;
                        double wi = free_[i] ? 1.0 : 0.0, wj = free_[j] ? 1.0 : 0.0;
                        double wsum = wi + wj;
                        if (wsum <= 0.0) continue;
                        double si = 2.0*c*wi/wsum, sj = 2.0*c*wj/wsum;
                        p[3*i]   += si*dx; p[3*i+1] += si*dy; p[3*i+2] += si*dz;
                        p[3*j]   -= sj*dx; p[3*j+1] -= sj*dy; p[3*j+2] -= sj*dz;
                        any = 1; fixed_any = 1;
                    }
                    if (!any) break;
                }
                if (thick > 0.0) {
                    for (int i = 0; i < n; ++i) {
                        if (!free_[i]) continue;
                        double d, nn[3];
                        sdf_sample(grid, nrm, lo, cell, dims, &p[3*i], &d, nn);
                        if (d < thick) {

                            double push = thick - d;
                            if (push > 0.3) push = 0.3;
                            for (int k = 0; k < 3; ++k) p[3*i+k] += push * nn[k];
                            fixed_any = 1;
                        }
                    }
                }
                if (!fixed_any) break;
            }
            for (int i = 0; i < n; ++i) {
                if (!free_[i]) continue;
                for (int k = 0; k < 3; ++k) v[3*i+k] = (p[3*i+k]-x[3*i+k]) / dt;
                double d, nn[3];
                sdf_sample(grid, nrm, lo, cell, dims, &p[3*i], &d, nn);
                if (d < thick + 1e-3) {
                    double vn = v[3*i]*nn[0]+v[3*i+1]*nn[1]+v[3*i+2]*nn[2];
                    double keep = vn > 0.0 ? vn : 0.0;
                    for (int k = 0; k < 3; ++k)
                        v[3*i+k] = (v[3*i+k]-vn*nn[k])*(1.0-friction) + keep*nn[k];
                }
                double sp = sqrt(v[3*i]*v[3*i]+v[3*i+1]*v[3*i+1]+v[3*i+2]*v[3*i+2]);
                if (sp > max_vel) { double r = max_vel/sp; for(int k=0;k<3;++k) v[3*i+k]*=r; }
                for (int k = 0; k < 3; ++k) x[3*i+k] = p[3*i+k];
            }
        }
    }
}
