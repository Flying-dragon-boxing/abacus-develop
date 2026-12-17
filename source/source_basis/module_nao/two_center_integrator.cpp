#include "source_basis/module_nao/two_center_integrator.h"

#include "source_base/vector3.h"
#include "source_base/ylm.h"

TwoCenterIntegrator::TwoCenterIntegrator():
    is_tabulated_(false),
    op_('\0')
{
}

void TwoCenterIntegrator::tabulate(const RadialCollection& bra,
                                   const RadialCollection& ket,
                                   const char op,
                                   const int nr,
                                   const double cutoff)
{
    op_ = op;
    table_.build(bra, ket, op, nr, cutoff);
    RealGauntTable::instance().build(std::max(bra.lmax(), ket.lmax()));
    is_tabulated_ = true;
}

void TwoCenterIntegrator::calculate(const int itype1,
                                    const int l1,
                                    const int izeta1,
                                    const int m1,
                                    const int itype2,
                                    const int l2,
                                    const int izeta2,
                                    const int m2,
                                    const ModuleBase::Vector3<double>& vR, // R = R2 - R1
                                    double* out,
                                    double* grad_out,
                                    double* hess_out) const
{
#ifdef __DEBUG
    assert( is_tabulated_ );
    assert( out || grad_out || hess_out );
#endif

    if (out) *out = 0.0;
    if (grad_out) std::fill(grad_out, grad_out + 3, 0.0);
    if (hess_out) std::fill(hess_out, hess_out + 9, 0.0);

    double R = vR.norm();
    if (R > table_.rmax())
    {
        return;
    }

    if (m1 > l1 || m1 < -l1 || m2 > l2 || m2 < -l2)
    {
        ModuleBase::WARNING("TwoCenterIntegrator", "m should be in range [-l, l].");
        return;
    }

    // Check angular momentum limitation for Hessian computation
    if (hess_out && (l1 + l2 > 6))
    {
        ModuleBase::WARNING_QUIT("TwoCenterIntegrator::calculate",
            "Hessian computation not supported for l1+l2 > 6");
    }

    // unit vector along R
    ModuleBase::Vector3<double> uR = (R == 0.0 ? ModuleBase::Vector3<double>(0., 0., 1.) : vR / R);

    // generate all necessary real (solid) spherical harmonics
    const int lmax = l1 + l2;
    const int nlm_size = (lmax + 1) * (lmax + 1);
    std::vector<double> Rl_Y(nlm_size);
    ModuleBase::Ylm::rl_sph_harm(lmax, vR[0], vR[1], vR[2], Rl_Y);

    constexpr int kStackGradSize = 121 * 3; // sufficient for lmax <= 10
    double grad_stack[kStackGradSize];
    std::vector<double> grad_heap;
    double* grad_Rl_Y = nullptr;
    if (grad_out || hess_out)
    {
        if (nlm_size * 3 <= kStackGradSize)
        {
            grad_Rl_Y = grad_stack;
        }
        else
        {
            grad_heap.resize(nlm_size * 3);
            grad_Rl_Y = grad_heap.data();
        }
        ModuleBase::Ylm::grad_rl_sph_harm(lmax, vR[0], vR[1], vR[2], Rl_Y.data(), grad_Rl_Y);
    }

    std::vector<std::vector<double>> hess_Rl_Y;
    if (hess_out) ModuleBase::Ylm::hes_rl_sph_harm(lmax, vR[0], vR[1], vR[2], hess_Rl_Y);

    double tmp[3] = {0.0, 0.0, 0.0};
    double* S_by_Rl = tmp;
    double* d_S_by_Rl = (grad_out || hess_out) ? tmp + 1 : nullptr;
    double* d2_S_by_Rl = hess_out ? tmp + 2 : nullptr;

    // the sign is given by i^(l1-l2-l) = (-1)^((l1-l2-l)/2)
    int sign = (l1 - l2 - std::abs(l1 - l2)) % 4 == 0 ? 1 : -1;
    for (int l = std::abs(l1 - l2); l <= l1 + l2; l += 2)
    {
        // look up S/R^l, (d/dR)(S/R^l), and (d²/dR²)(S/R^l) from the radial table
        table_.lookup(itype1, l1, izeta1, itype2, l2, izeta2, l, R, S_by_Rl, d_S_by_Rl, d2_S_by_Rl);

        for (int m = -l; m <= l; ++m)
        {
            double G = RealGauntTable::instance()(l1, l2, l, m1, m2, m);
            int lm_idx = ylm_index(l, m);

            if (out)
            {
                *out += sign * G * (*S_by_Rl) * Rl_Y[lm_idx];
            }

            if (grad_out)
            {
                for (int i = 0; i < 3; ++i)
                {
                    grad_out[i] += sign * G * ( (*d_S_by_Rl) * uR[i] * Rl_Y[lm_idx]
                                                + (*S_by_Rl) * grad_Rl_Y[lm_idx*3 + i] );
                }
            }

            if (hess_out)
            {
                // Convert 6-element symmetric format to 9-element full matrix
                // hess_Rl_Y[lm_idx] = [H_xx, H_xy, H_xz, H_yy, H_yz, H_zz]
                double H_full[9] = {
                    hess_Rl_Y[lm_idx][0], hess_Rl_Y[lm_idx][1], hess_Rl_Y[lm_idx][2],
                    hess_Rl_Y[lm_idx][1], hess_Rl_Y[lm_idx][3], hess_Rl_Y[lm_idx][4],
                    hess_Rl_Y[lm_idx][2], hess_Rl_Y[lm_idx][4], hess_Rl_Y[lm_idx][5]
                };

                for (int alpha = 0; alpha < 3; ++alpha)
                {
                    for (int beta = 0; beta < 3; ++beta)
                    {
                        int idx = alpha * 3 + beta;

                        // Product rule: d²(f*g)/dα dβ = f''*g + f'*g'_α + f'*g'_β + f*g''
                        double term1 = (*d2_S_by_Rl) * uR[alpha] * uR[beta] * Rl_Y[lm_idx];

                        // Derivative of unit vector: du_α/dR_β = (δ_αβ - u_α*u_β)/R
                        double du_dR = (alpha == beta ? 1.0 : 0.0) - uR[alpha] * uR[beta];
                        if (R > 1e-10) du_dR /= R;
                        else du_dR = 0.0;

                        double term2 = (*d_S_by_Rl) * (du_dR * Rl_Y[lm_idx]
                                                      + uR[alpha] * grad_Rl_Y[lm_idx*3 + beta]
                                                      + uR[beta] * grad_Rl_Y[lm_idx*3 + alpha]);
                        double term3 = (*S_by_Rl) * H_full[idx];

                        hess_out[idx] += sign * G * (term1 + term2 + term3);
                    }
                }
            }
        }
        sign = -sign;
    }
}

void TwoCenterIntegrator::snap(const int itype1, 
                               const int l1, 
                               const int izeta1, 
                               const int m1, 
                               const int itype2,
                               const ModuleBase::Vector3<double>& vR,
                               const bool deriv,
                               std::vector<std::vector<double>>& out) const
{
#ifdef __DEBUG
    assert( is_tabulated_ );
#endif

    out.resize(deriv ? 4 : 1);

    // total number of ket functions (including all m!)
    int num_ket = 0;
    for (int l2 = 0; l2 <= table_.lmax_ket(); ++l2)
    {
        num_ket += (2 * l2 + 1) * table_.nchi_ket(itype2, l2);
    }

    if (num_ket == 0)
    {
        return;
    }

    for(size_t i = 0; i < out.size(); ++i)
    {
        out[i].resize(num_ket);
        std::fill(out[i].begin(), out[i].end(), 0.0);
    }

    const double R = vR.norm();
    if (R > table_.rmax() || m1 > l1 || m1 < -l1)
    {
        if (R <= table_.rmax())
        {
            ModuleBase::WARNING("TwoCenterIntegrator", "m should be in range [-l, l].");
        }
        return;
    }

    // Precompute solid spherical harmonics once up to l1 + lmax_ket for all ket orbitals.
    const int lmax_ket = table_.lmax_ket();
    const int lmax_all = l1 + lmax_ket;
    const int nlm_all = (lmax_all + 1) * (lmax_all + 1);
    std::vector<double> Rl_Y(nlm_all);
    ModuleBase::Ylm::rl_sph_harm(lmax_all, vR[0], vR[1], vR[2], Rl_Y);

    constexpr int kStackGradSize = 121 * 3;
    double grad_stack[kStackGradSize];
    std::vector<double> grad_heap;
    double* grad_Rl_Y = nullptr;
    if (deriv)
    {
        if (nlm_all * 3 <= kStackGradSize)
        {
            grad_Rl_Y = grad_stack;
        }
        else
        {
            grad_heap.resize(nlm_all * 3);
            grad_Rl_Y = grad_heap.data();
        }
        ModuleBase::Ylm::grad_rl_sph_harm(lmax_all, vR[0], vR[1], vR[2], Rl_Y.data(), grad_Rl_Y);
    }

    const ModuleBase::Vector3<double> uR = (R == 0.0 ? ModuleBase::Vector3<double>(0., 0., 1.) : vR / R);
    const RealGauntTable& gaunt = RealGauntTable::instance();

    constexpr int kStackLSize = 32;
    double S_stack[kStackLSize];
    double dS_stack[kStackLSize];
    std::vector<double> S_heap;
    std::vector<double> dS_heap;

    int index = 0;
    for (int l2 = 0; l2 <= lmax_ket; ++l2)
    {
        const int l_min = std::abs(l1 - l2);
        const int l_max = l1 + l2;
        const int n_l = (l_max - l_min) / 2 + 1;
        double* S_arr = S_stack;
        double* dS_arr = dS_stack;
        if (n_l > kStackLSize)
        {
            S_heap.resize(n_l);
            dS_heap.resize(n_l);
            S_arr = S_heap.data();
            dS_arr = dS_heap.data();
        }

        const int init_sign = (l1 - l2 - l_min) % 4 == 0 ? 1 : -1;

        for (int izeta2 = 0; izeta2 < table_.nchi_ket(itype2, l2); ++izeta2)
        {
            // Radial table lookup depends only on (l2, izeta2, l, R), not m2.
            for (int il = 0, l = l_min; l <= l_max; ++il, l += 2)
            {
                table_.lookup(itype1, l1, izeta1, itype2, l2, izeta2, l, R, &S_arr[il], deriv ? &dS_arr[il] : nullptr);
            }

            // NOTE: here the order of m is consistent with the rest of ABACUS
            // i.e., 0, 1, -1, 2, -2, 3, -3, ...
            // whether it should be rearranged to -l, -l+1, ..., l will be studied later
            for (int mm2 = 0; mm2 <= 2 * l2; ++mm2)
            {
                const int m2 = (mm2 % 2 == 0) ? -mm2 / 2 : (mm2 + 1) / 2;
                double val = 0.0;
                double gx = 0.0, gy = 0.0, gz = 0.0;

                int sign = init_sign;
                for (int il = 0, l = l_min; l <= l_max; ++il, l += 2)
                {
                    const double S_by_Rl = S_arr[il];
                    const double d_S_by_Rl = deriv ? dS_arr[il] : 0.0;
                    for (int m = -l; m <= l; ++m)
                    {
                        const double G = gaunt(l1, l2, l, m1, m2, m);
                        const int lm_idx = ylm_index(l, m);
                        const double sG = sign * G;
                        val += sG * S_by_Rl * Rl_Y[lm_idx];
                        if (deriv)
                        {
                            const double rly = Rl_Y[lm_idx];
                            const double* g = &grad_Rl_Y[lm_idx * 3];
                            gx += sG * (d_S_by_Rl * uR[0] * rly + S_by_Rl * g[0]);
                            gy += sG * (d_S_by_Rl * uR[1] * rly + S_by_Rl * g[1]);
                            gz += sG * (d_S_by_Rl * uR[2] * rly + S_by_Rl * g[2]);
                        }
                    }
                    sign = -sign;
                }

                out[0][index] = val;
                if (deriv)
                {
                    out[1][index] = gx;
                    out[2][index] = gy;
                    out[3][index] = gz;
                }

                ++index;
            }
        }
    }
}

int TwoCenterIntegrator::ylm_index(const int l, const int m) const
{
    return l * l + (m > 0 ? 2 * m - 1 : -2 * m);
}
