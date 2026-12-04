// SOLVER_OUTER_GHOST_EXTRAP: fills the padding beyond a block's physical faces
// by degree-p Lagrange extrapolation through the face node and the p nodes
// inside it, so derivatives can use the interior operator up to the face.
// CITE: Dendro-GR 9464636, BSSN_GR/src/outer_bc.cpp (BSSN_OUTER_GHOST_EXTRAP).
#pragma once

#include <cstddef>

namespace dsolve {

constexpr unsigned int kMaxGhostDegree = 8, kMaxGhostPad = 8;

inline bool outer_ghost_extrap_fits(const unsigned int *sz, unsigned int pad,
                                    unsigned int p) {
    if (p == 0u || p > kMaxGhostDegree || pad > kMaxGhostPad) return false;
    for (unsigned int axis = 0; axis < 3; axis++)
        if (sz[axis] < 2 * pad + p + 1) return false;
    return true;
}

// Axes go x, y, z, so edge and corner ghosts are tensor-product
// extrapolations. Call only where outer_ghost_extrap_fits().
inline void outer_ghost_extrap(double *f, const unsigned int *sz,
                               unsigned int pad, unsigned int bflag,
                               unsigned int p) {
    // weights of the nodes 0..p inside the face for the ghost at distance d
    double weights[kMaxGhostPad][kMaxGhostDegree + 1];
    for (unsigned int ghost = 0; ghost < pad; ghost++)
        for (unsigned int n = 0; n <= p; n++) {
            double w = 1.0;
            for (unsigned int m = 0; m <= p; m++)
                if (m != n) w *= (-(double)(ghost + 1) - m) / ((double)n - m);
            weights[ghost][n] = w;
        }

    const size_t stride[3] = {1, sz[0], (size_t)sz[0] * sz[1]};
    for (unsigned int axis = 0; axis < 3; axis++) {
        const unsigned int across1 = (axis + 1) % 3, across2 = (axis + 2) % 3;
        for (unsigned int high = 0; high < 2; high++) {
            if (!(bflag & (1u << (2 * axis + high)))) continue;
            const size_t face = high ? sz[axis] - pad - 1 : pad;
            const long inward = high ? -(long)stride[axis] : (long)stride[axis];
            for (unsigned int k = 0; k < sz[across2]; k++)
                for (unsigned int j = 0; j < sz[across1]; j++) {
                    double *face_node = f + face * stride[axis] +
                                        j * stride[across1] +
                                        k * stride[across2];
                    for (unsigned int ghost = 0; ghost < pad; ghost++) {
                        const double *w = weights[ghost];
                        double v        = 0.0;
                        for (long n = 0; n <= (long)p; n++)
                            v += w[n] * face_node[n * inward];
                        face_node[-(long)(ghost + 1) * inward] = v;
                    }
                }
        }
    }
}

}  // namespace dsolve
