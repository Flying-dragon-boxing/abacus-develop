#include "op_pw_exx.h"
#include "source_base/parallel_reduce.h"
#include "source_io/module_parameter/parameter.h"

#include <cmath>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <vector>

#ifdef __CUDA
#include <cuda_runtime_api.h>
#endif

namespace hamilt
{
namespace
{
inline double exx_grid_factor(const ModuleBase::Vector3<double>& q_d,
                              const bool gamma_extrapolation,
                              const double nqs_half1,
                              const double nqs_half2,
                              const double nqs_half3)
{
    if (!gamma_extrapolation)
    {
        return 1.0;
    }
    const double epsilon = 1e-6; // this follows the isint judgement in q-e
    const std::function<bool(double)> isint = [epsilon](const double x) {
        return std::abs(x - std::round(x)) < epsilon;
    };
    if (isint(q_d[0] * nqs_half1) && isint(q_d[1] * nqs_half2) && isint(q_d[2] * nqs_half3))
    {
        return 0.0;
    }
    return 8.0 / 7.0;
}
} // namespace
#ifdef __CUDA
namespace
{
class CudaHostRegistration
{
  public:
    CudaHostRegistration(void *data, std::size_t bytes, bool enabled) : data_(data)
    {
        if (enabled)
        {
            const cudaError_t err = cudaHostRegister(data_, bytes, cudaHostRegisterPortable);
            if (err != cudaSuccess)
            {
                throw std::runtime_error("failed to register potential CPU memory operations");
            }
            registered_ = true;
        }
    }

    ~CudaHostRegistration()
    {
        if (registered_)
        {
            cudaHostUnregister(data_);
        }
    }

    CudaHostRegistration(const CudaHostRegistration &) = delete;
    CudaHostRegistration &operator=(const CudaHostRegistration &) = delete;

  private:
    void *data_;
    bool registered_ = false;
};
} // namespace
#endif

extern template class OperatorEXXPW<std::complex<float>, base_device::DEVICE_CPU>;
extern template class OperatorEXXPW<std::complex<double>, base_device::DEVICE_CPU>;
#if ((defined __CUDA) || (defined __ROCM))
extern template class OperatorEXXPW<std::complex<float>, base_device::DEVICE_GPU>;
extern template class OperatorEXXPW<std::complex<double>, base_device::DEVICE_GPU>;
#endif

template <typename Real, typename Device>
void get_exx_potential(
    const K_Vectors *kv,
    const ModulePW::PW_Basis_K *wfcpw,
    ModulePW::PW_Basis *rhopw_dev,
    Real *pot,
    double tpiba,
    bool gamma_extrapolation,
    double ucell_omega,
    int ik,
    int iq,
    bool is_stress,
    const CoulombParam &coulomb_param_in,
    const std::vector<std::vector<double>> &fock_div,
    const std::vector<std::vector<double>> &erfc_div)
{
    using syncmem_real_c2d_op = base_device::memory::synchronize_memory_op<Real, Device, base_device::DEVICE_CPU>;

    Real nqs_half1 = 0.5 * kv->nmp[0];
    Real nqs_half2 = 0.5 * kv->nmp[1];
    Real nqs_half3 = 0.5 * kv->nmp[2];

    int nks = wfcpw->nks;
    int npw = rhopw_dev->npw;
    double tpiba2 = tpiba * tpiba;
    std::vector<ModuleBase::Vector3<double>> qvec_c, qvec_d;
#ifdef __MPI
    kv->para_k.gatherkvec(kv->kvec_c, qvec_c);
    kv->para_k.gatherkvec(kv->kvec_d, qvec_d);
#else
    qvec_c = kv->kvec_c;
    qvec_d = kv->kvec_d;
#endif

    if (ik >= nks)
    {
        return;
    }

    std::vector<Real> pot_cpu(npw, 0);

    // calculate Fock pot
    std::map<Conv_Coulomb_Pot_K::Coulomb_Type, std::vector<std::map<std::string, std::string>>>::const_iterator
        it_fock = coulomb_param_in.find(Conv_Coulomb_Pot_K::Coulomb_Type::Fock);
    if (it_fock != coulomb_param_in.end())
    {
        for (int i = 0; i < it_fock->second.size(); i++)
        {
            std::map<std::string, std::string> param = it_fock->second[i];
            // Stress handles the q=0 exx_div strain derivative separately.
            const double exx_div = is_stress ? 0.0 : fock_div[ik][i];
            double alpha = std::stod(param["alpha"]);
            const ModuleBase::Vector3<double> k_c = wfcpw->kvec_c[ik];
            const ModuleBase::Vector3<double> k_d = wfcpw->kvec_d[ik];
            const ModuleBase::Vector3<double> q_c = qvec_c[iq];
            const ModuleBase::Vector3<double> q_d = qvec_d[iq];

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int ig = 0; ig < rhopw_dev->npw; ig++)
            {
                const ModuleBase::Vector3<double> g_d = rhopw_dev->gdirect[ig];
                const ModuleBase::Vector3<double> kqg_d = k_d - q_d + g_d;
                const Real grid_factor = static_cast<Real>(
                    exx_grid_factor(kqg_d, gamma_extrapolation, nqs_half1, nqs_half2, nqs_half3));

                const Real gg = (k_c - q_c + rhopw_dev->gcar[ig]).norm2() * tpiba2;
                if (gg >= 1e-8)
                {
                    const Real fac = -ModuleBase::FOUR_PI * ModuleBase::e2 / gg;
                    pot_cpu[ig] += fac * grid_factor * alpha;
                }
                else if (!is_stress)
                {
                    // Stress handles the q=0 exx_div strain derivative separately.
                    pot_cpu[ig] += exx_div * alpha;
                }
            }
        }
    }

    // calculate erfc pot
    std::map<Conv_Coulomb_Pot_K::Coulomb_Type, std::vector<std::map<std::string, std::string>>>::const_iterator
        it_erfc = coulomb_param_in.find(Conv_Coulomb_Pot_K::Coulomb_Type::Erfc);
    if (it_erfc != coulomb_param_in.end())
    {
        for (int i = 0; i < it_erfc->second.size(); i++)
        {
            std::map<std::string, std::string> param = it_erfc->second[i];
            double erfc_omega = std::stod(param["omega"]);
            double erfc_omega2 = erfc_omega * erfc_omega;
            double alpha = std::stod(param["alpha"]);
            const double exx_div = is_stress ? 0.0 : erfc_div[ik][i];
            const ModuleBase::Vector3<double> k_c = wfcpw->kvec_c[ik];
            const ModuleBase::Vector3<double> k_d = wfcpw->kvec_d[ik];
            const ModuleBase::Vector3<double> q_c = qvec_c[iq];
            const ModuleBase::Vector3<double> q_d = qvec_d[iq];

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int ig = 0; ig < rhopw_dev->npw; ig++)
            {
                const ModuleBase::Vector3<double> g_d = rhopw_dev->gdirect[ig];
                const ModuleBase::Vector3<double> kqg_d = k_d - q_d + g_d;
                const Real grid_factor = static_cast<Real>(
                    exx_grid_factor(kqg_d, gamma_extrapolation, nqs_half1, nqs_half2, nqs_half3));

                const Real gg = (k_c - q_c + rhopw_dev->gcar[ig]).norm2() * tpiba2;
                if (gg >= 1e-8)
                {
                    const Real fac = -ModuleBase::FOUR_PI * ModuleBase::e2 / gg;
                    pot_cpu[ig] += fac * (1.0 - std::exp(-gg / 4.0 / erfc_omega2)) * grid_factor * alpha;
                }
                else
                {
                    if (!gamma_extrapolation)
                    {
                        if (is_stress)
                        {
                            // Finite q=0 limit is strain-independent; exx_div is handled separately.
                            pot_cpu[ig] += (-ModuleBase::PI * ModuleBase::e2 / erfc_omega2) * alpha;
                        }
                        else
                        {
                            pot_cpu[ig] += (exx_div - ModuleBase::PI * ModuleBase::e2 / erfc_omega2) * alpha;
                        }
                    }
                    else if (!is_stress)
                    {
                        pot_cpu[ig] += exx_div * alpha;
                    }
                }
            }
        }
    }

    // copy the potential to the device memory
    Real *pot_cpu_data = pot_cpu.data();
#ifdef __CUDA
    const bool use_gpu = PARAM.inp.device == "gpu";
    const std::size_t bytes = sizeof(Real) * npw;
    CudaHostRegistration registration(pot_cpu_data, bytes, use_gpu);
#endif
    syncmem_real_c2d_op()(pot, pot_cpu_data, npw);
}

template <typename Real, typename Device>
void get_exx_stress_potential(
    const K_Vectors *kv,
    const ModulePW::PW_Basis_K *wfcpw,
    ModulePW::PW_Basis *rhopw_dev,
    Real *pot,
    double tpiba,
    bool gamma_extrapolation,
    double ucell_omega,
    int ik,
    int iq,
    const CoulombParam &coulomb_param_in)
{
    using syncmem_real_c2d_op = base_device::memory::synchronize_memory_op<Real, Device, base_device::DEVICE_CPU>;

    const double nqs_half1 = 0.5 * kv->nmp[0];
    const double nqs_half2 = 0.5 * kv->nmp[1];
    const double nqs_half3 = 0.5 * kv->nmp[2];

    const int nks = wfcpw->nks;
    const int npw = rhopw_dev->npw;
    const double tpiba2 = tpiba * tpiba;
    std::vector<ModuleBase::Vector3<double>> qvec_c;
    std::vector<ModuleBase::Vector3<double>> qvec_d;
#ifdef __MPI
    kv->para_k.gatherkvec(kv->kvec_c, qvec_c);
    kv->para_k.gatherkvec(kv->kvec_d, qvec_d);
#else
    qvec_c = kv->kvec_c;
    qvec_d = kv->kvec_d;
#endif

    if (ik >= nks)
    {
        return;
    }

    std::vector<Real> pot_cpu(npw, 0);

    // Compute -2 * dV/d(q^2) summed over all Coulomb kernels so that
    // stress_exx needs no division by pot and handles gamma_extrapolation
    // and multi-kernel functionals without cross terms.
    std::map<Conv_Coulomb_Pot_K::Coulomb_Type, std::vector<std::map<std::string, std::string>>>::const_iterator
        it_fock = coulomb_param_in.find(Conv_Coulomb_Pot_K::Coulomb_Type::Fock);
    if (it_fock != coulomb_param_in.end())
    {
        for (const std::map<std::string, std::string> &param : it_fock->second)
        {
            const double alpha = std::stod(param.at("alpha"));
            const ModuleBase::Vector3<double> k_c = wfcpw->kvec_c[ik];
            const ModuleBase::Vector3<double> k_d = wfcpw->kvec_d[ik];
            const ModuleBase::Vector3<double> q_c = qvec_c[iq];
            const ModuleBase::Vector3<double> q_d = qvec_d[iq];

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int ig = 0; ig < rhopw_dev->npw; ig++)
            {
                const ModuleBase::Vector3<double> g_d = rhopw_dev->gdirect[ig];
                const ModuleBase::Vector3<double> kqg_d = k_d - q_d + g_d;
                const Real grid_factor = static_cast<Real>(
                    exx_grid_factor(kqg_d, gamma_extrapolation, nqs_half1, nqs_half2, nqs_half3));

                const Real gg = (k_c - q_c + rhopw_dev->gcar[ig]).norm2() * tpiba2;
                if (gg >= 1e-8)
                {
                    // V(q^2) = -4*pi*e2 / q^2  =>  -2 * dV/d(q^2) = -8*pi*e2 / q^4
                    const Real dqq = -2.0 * ModuleBase::FOUR_PI * ModuleBase::e2 / (gg * gg);
                    pot_cpu[ig] += dqq * grid_factor * alpha;
                }
            }
        }
    }

    std::map<Conv_Coulomb_Pot_K::Coulomb_Type, std::vector<std::map<std::string, std::string>>>::const_iterator
        it_erfc = coulomb_param_in.find(Conv_Coulomb_Pot_K::Coulomb_Type::Erfc);
    if (it_erfc != coulomb_param_in.end())
    {
        for (const std::map<std::string, std::string> &param : it_erfc->second)
        {
            const double erfc_omega = std::stod(param.at("omega"));
            const double erfc_omega2 = erfc_omega * erfc_omega;
            const double alpha = std::stod(param.at("alpha"));
            const ModuleBase::Vector3<double> k_c = wfcpw->kvec_c[ik];
            const ModuleBase::Vector3<double> k_d = wfcpw->kvec_d[ik];
            const ModuleBase::Vector3<double> q_c = qvec_c[iq];
            const ModuleBase::Vector3<double> q_d = qvec_d[iq];

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int ig = 0; ig < rhopw_dev->npw; ig++)
            {
                const ModuleBase::Vector3<double> g_d = rhopw_dev->gdirect[ig];
                const ModuleBase::Vector3<double> kqg_d = k_d - q_d + g_d;
                const Real grid_factor = static_cast<Real>(
                    exx_grid_factor(kqg_d, gamma_extrapolation, nqs_half1, nqs_half2, nqs_half3));

                const Real gg = (k_c - q_c + rhopw_dev->gcar[ig]).norm2() * tpiba2;
                if (gg >= 1e-8)
                {
                    const double u = gg / (4.0 * erfc_omega2);
                    const double exp_mu = std::exp(-u);
                    // V(q^2) = -4*pi*e2/q^2 * (1 - exp(-u))
                    // -2 * dV/d(q^2) = -8*pi*e2/q^4 * (1 - (1 + u)*exp(-u))
                    const Real dqq = -2.0 * ModuleBase::FOUR_PI * ModuleBase::e2
                                     * (1.0 - (1.0 + u) * exp_mu) / (gg * gg);
                    pot_cpu[ig] += dqq * grid_factor * alpha;
                }
            }
        }
    }

    // copy the potential to the device memory
    Real *pot_cpu_data = pot_cpu.data();
#ifdef __CUDA
    const bool use_gpu = PARAM.inp.device == "gpu";
    const std::size_t bytes = sizeof(Real) * npw;
    CudaHostRegistration registration(pot_cpu_data, bytes, use_gpu);
#endif
    syncmem_real_c2d_op()(pot, pot_cpu_data, npw);
}

// Auxiliary-function correction evaluated at G+k-q for each target k.
// Retains the supplied source k-point weights, including nonuniform weights.
// Normalized by the total source weight at the sampled zero modes.
// References:
// Gygi and Baldereschi, Phys. Rev. B 34, 4405 (1986), https://doi.org/10.1103/PhysRevB.34.4405.
// Sorouri, Foulkes and Hine, J. Chem. Phys. 124, 064105 (2006), https://doi.org/10.1063/1.2166016.
double exx_divergence(
    const double &erfc_omega,
    const std::vector<ModuleBase::Vector3<double>> &qvec_c,
    const std::vector<ModuleBase::Vector3<double>> &qvec_d,
    const std::vector<double> &weights,
    const ModuleBase::Vector3<double> &k_c,
    const ModuleBase::Vector3<double> &k_d,
    const ModulePW::PW_Basis &rho_basis,
    const double &source_cutoff,
    const double &exchange_cutoff,
    const int *nmp,
    const bool &gamma_extrapolation,
    const double &omega)
{
    const double alpha = 10.0 / source_cutoff;
    const double tpiba2 = rho_basis.tpiba * rho_basis.tpiba;
    const double ggecut = exchange_cutoff / tpiba2;
    double div = 0.0;
    double zero_weight = 0.0;
    for (std::size_t iq = 0; iq < weights.size(); ++iq)
    {
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : div, zero_weight)
#endif
        for (int ig = 0; ig < rho_basis.npw; ++ig)
        {
            if (rho_basis.gg[ig] > ggecut)
            {
                continue;
            }
            const ModuleBase::Vector3<double> q_c = k_c - qvec_c[iq] + rho_basis.gcar[ig];
            const ModuleBase::Vector3<double> q_d = k_d - qvec_d[iq] + rho_basis.gdirect[ig];
            const double qq = q_c.norm2();
            if (qq * tpiba2 < 1e-8)
            {
                zero_weight += weights[iq];
                continue;
            }
            double grid_factor = 1.0;
            if (gamma_extrapolation)
            {
                bool coarse_point = true;
                for (int axis = 0; axis < 3; ++axis)
                {
                    const double coordinate = q_d[axis] * nmp[axis] * 0.5;
                    coarse_point = coarse_point && std::abs(coordinate - std::round(coordinate)) < 1e-6;
                }
                grid_factor = coarse_point ? 0.0 : 8.0 / 7.0;
            }
            double value = std::exp(-alpha * qq) / qq;
            if (erfc_omega > 0.0)
            {
                value *= -std::expm1(-qq * tpiba2 / (4.0 * erfc_omega * erfc_omega));
            }
            div += weights[iq] * value * grid_factor;
        }
    }
    Parallel_Reduce::reduce_pool(div);
    Parallel_Reduce::reduce_pool(zero_weight);
    // Independent target paths receive a correction only at sampled zero modes.
    if (zero_weight == 0.0)
    {
        return 0.0;
    }
    if (!gamma_extrapolation)
    {
        const double finite_part = erfc_omega > 0.0 ? tpiba2 / (4.0 * erfc_omega * erfc_omega) : -alpha;
        div += zero_weight * finite_part;
    }
    // Analytic radial Gaussian integral, with beta in physical reciprocal units.
    const double beta = alpha / tpiba2;
    double integral = 1.0 / std::sqrt(ModuleBase::PI * beta);
    if (erfc_omega > 0.0)
    {
        integral -= 1.0 / std::sqrt(ModuleBase::PI * (beta + 1.0 / (4.0 * erfc_omega * erfc_omega)));
    }
    div *= ModuleBase::e2 * ModuleBase::FOUR_PI / tpiba2;
    div -= ModuleBase::e2 * omega * integral;
    // The source occupation already contains the quadrature weight.
    return div / zero_weight;
}

void cal_exx_divs(
    const CoulombParam &coulomb_param,
    const K_Vectors &source_points,
    const ModulePW::PW_Basis_K &target_basis,
    const ModulePW::PW_Basis &rho_basis,
    const double &source_cutoff,
    const double &exchange_cutoff,
    const bool &gamma_extrapolation,
    const double &omega,
    const int &nspin,
    const int &my_rank,
    const int &my_pool,
    std::vector<std::vector<double>> *fock_div,
    std::vector<std::vector<double>> *erfc_div)
{
    std::vector<ModuleBase::Vector3<double>> qvec_c;
    std::vector<ModuleBase::Vector3<double>> qvec_d;
    const int nq = source_points.get_nkstot_nospin();
    const int spin_mult = source_points.get_spin_mult();
    const int nq_local = source_points.get_nks() / spin_mult;
    const double spin_deg = nspin == 1 ? 2.0 : 1.0;
    std::vector<double> weights(nq, 0.0);
#ifdef __MPI
    source_points.para_k.gatherkvec(source_points.kvec_c, qvec_c);
    source_points.para_k.gatherkvec(source_points.kvec_d, qvec_d);
    if (my_rank == source_points.para_k.get_startpro_pool(my_pool))
    {
        const int start = source_points.para_k.startk_pool[my_pool];
        for (int iq = 0; iq < nq_local; ++iq)
        {
            weights[start + iq] = source_points.wk[iq] / spin_deg;
        }
    }
    Parallel_Reduce::reduce_all(weights.data(), nq);
#else
    qvec_c = source_points.kvec_c;
    qvec_d = source_points.kvec_d;
    for (int iq = 0; iq < nq_local; ++iq)
    {
        weights[iq] = source_points.wk[iq] / spin_deg;
    }
#endif
    fock_div->assign(target_basis.nks, std::vector<double>());
    erfc_div->assign(target_basis.nks, std::vector<double>());
    for (const CoulombParam::value_type &component : coulomb_param)
    {
        const bool screened = component.first == Conv_Coulomb_Pot_K::Coulomb_Type::Erfc;
        if (!screened && component.first != Conv_Coulomb_Pot_K::Coulomb_Type::Fock)
        {
            continue;
        }
        std::vector<std::vector<double>> &corrections = screened ? *erfc_div : *fock_div;
        for (int ik = 0; ik < target_basis.nks; ++ik)
        {
            for (const std::map<std::string, std::string> &param : component.second)
            {
                double correction = 0.0;
                if (!screened || param.at("singularity_correction") == "gygi")
                {
                    const double screening = screened ? std::stod(param.at("omega")) : 0.0;
                    correction = exx_divergence(
                        screening, qvec_c, qvec_d, weights, target_basis.kvec_c[ik], target_basis.kvec_d[ik], rho_basis,
                        source_cutoff, exchange_cutoff, source_points.nmp, gamma_extrapolation, omega);
                }
                corrections[ik].push_back(correction);
            }
        }
    }
}
void exx_divergence_stress(const K_Vectors* kv,
                           const ModulePW::PW_Basis_K* wfcpw,
                           const ModulePW::PW_Basis* rhopw,
                           double tpiba,
                           double ggecut_exx,
                           bool gamma_extrapolation,
                           const CoulombParam& coulomb_param_in,
                           ModuleBase::matrix& div_stress)
{
    div_stress.zero_out();

    const double nqs_half1 = 0.5 * kv->nmp[0];
    const double nqs_half2 = 0.5 * kv->nmp[1];
    const double nqs_half3 = 0.5 * kv->nmp[2];
    const int nk_fac = kv->get_spin_mult();
    const int nk_nospin = wfcpw->nks / nk_fac;
    const double alpha = 10.0 / wfcpw->gk_ecut;
    const double tpiba2 = tpiba * tpiba;
    const double scale = ModuleBase::e2 * ModuleBase::FOUR_PI / tpiba2;

    const std::function<void(Conv_Coulomb_Pot_K::Coulomb_Type, double, double)> accumulate_kernel =
        [&](const Conv_Coulomb_Pot_K::Coulomb_Type coulomb_type,
            const double erfc_omega,
            const double kernel_alpha) {
        double d_sum = 0.0;
        double d_00 = 0.0;
        double d_11 = 0.0;
        double d_22 = 0.0;
        double d_01 = 0.0;
        double d_02 = 0.0;
        double d_12 = 0.0;
        const double omega2 = erfc_omega * erfc_omega;

        for (int ik = 0; ik < nk_nospin; ik++)
        {
            const ModuleBase::Vector3<double> k_c = wfcpw->kvec_c[ik];
            const ModuleBase::Vector3<double> k_d = wfcpw->kvec_d[ik];
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : d_sum, d_00, d_11, d_22, d_01, d_02, d_12)
#endif
            for (int ig = 0; ig < rhopw->npw; ig++)
            {
                if (rhopw->gg[ig] > ggecut_exx)
                {
                    continue;
                }
                const ModuleBase::Vector3<double> q_c = k_c + rhopw->gcar[ig];
                const ModuleBase::Vector3<double> q_d = k_d + rhopw->gdirect[ig];
                const double qq = q_c.norm2();
                if (qq <= 1e-8)
                {
                    continue;
                }
                const double grid_factor = exx_grid_factor(q_d, gamma_extrapolation, nqs_half1, nqs_half2, nqs_half3);
                if (grid_factor == 0.0)
                {
                    continue;
                }
                const double exp_aq = std::exp(-alpha * qq);
                double val = 0.0;
                double dval_dqq = 0.0;
                if (coulomb_type == Conv_Coulomb_Pot_K::Coulomb_Type::Erfc)
                {
                    const double inv_4w2 = tpiba2 / (4.0 * omega2);
                    const double exp_u = std::exp(-qq * inv_4w2);
                    const double one_m_exp = 1.0 - exp_u;
                    val = exp_aq / qq * one_m_exp * grid_factor;
                    dval_dqq = exp_aq * ((-alpha / qq - 1.0 / (qq * qq)) * one_m_exp + inv_4w2 / qq * exp_u) * grid_factor;
                }
                else
                {
                    val = exp_aq / qq * grid_factor;
                    dval_dqq = -val * (1.0 / qq + alpha);
                }
                d_sum += val;
                const double m2_dval = -2.0 * dval_dqq;
                d_00 += m2_dval * q_c[0] * q_c[0];
                d_11 += m2_dval * q_c[1] * q_c[1];
                d_22 += m2_dval * q_c[2] * q_c[2];
                d_01 += m2_dval * q_c[0] * q_c[1];
                d_02 += m2_dval * q_c[0] * q_c[2];
                d_12 += m2_dval * q_c[1] * q_c[2];
            }
        }

        std::vector<double> buf = {d_sum, d_00, d_11, d_22, d_01, d_02, d_12};
        Parallel_Reduce::reduce_all(buf.data(), 7);

        double sum_total = buf[0];
        if (!gamma_extrapolation)
        {
            if (coulomb_type == Conv_Coulomb_Pot_K::Coulomb_Type::Erfc)
            {
                sum_total += tpiba2 / (4.0 * omega2);
            }
            else
            {
                sum_total -= alpha;
            }
        }

        const double pref = kernel_alpha * scale;
        const double d_sum_scaled = pref * sum_total;
        div_stress(0, 0) += d_sum_scaled - pref * buf[1];
        div_stress(1, 1) += d_sum_scaled - pref * buf[2];
        div_stress(2, 2) += d_sum_scaled - pref * buf[3];
        div_stress(0, 1) -= pref * buf[4];
        div_stress(0, 2) -= pref * buf[5];
        div_stress(1, 2) -= pref * buf[6];
    };

    std::map<Conv_Coulomb_Pot_K::Coulomb_Type, std::vector<std::map<std::string, std::string>>>::const_iterator
        it_fock = coulomb_param_in.find(Conv_Coulomb_Pot_K::Coulomb_Type::Fock);
    if (it_fock != coulomb_param_in.end())
    {
        for (const std::map<std::string, std::string> &param : it_fock->second)
        {
            const double kernel_alpha = std::stod(param.at("alpha"));
            accumulate_kernel(Conv_Coulomb_Pot_K::Coulomb_Type::Fock, 0.0, kernel_alpha);
        }
    }

    std::map<Conv_Coulomb_Pot_K::Coulomb_Type, std::vector<std::map<std::string, std::string>>>::const_iterator
        it_erfc = coulomb_param_in.find(Conv_Coulomb_Pot_K::Coulomb_Type::Erfc);
    if (it_erfc != coulomb_param_in.end())
    {
        for (const std::map<std::string, std::string> &param : it_erfc->second)
        {
            std::map<std::string, std::string>::const_iterator it_sc = param.find("singularity_correction");
            if (it_sc != param.end() && it_sc->second == "gygi")
            {
                const double erfc_omega = std::stod(param.at("omega"));
                const double kernel_alpha = std::stod(param.at("alpha"));
                accumulate_kernel(Conv_Coulomb_Pot_K::Coulomb_Type::Erfc, erfc_omega, kernel_alpha);
            }
        }
    }

    div_stress(1, 0) = div_stress(0, 1);
    div_stress(2, 0) = div_stress(0, 2);
    div_stress(2, 1) = div_stress(1, 2);
}
template void get_exx_potential<float, base_device::DEVICE_CPU>(
    const K_Vectors *,
    const ModulePW::PW_Basis_K *,
    ModulePW::PW_Basis *,
    float *,
    double,
    bool,
    double,
    int,
    int,
    bool,
    const CoulombParam &,
    const std::vector<std::vector<double>> &,
    const std::vector<std::vector<double>> &);
template void get_exx_potential<double, base_device::DEVICE_CPU>(
    const K_Vectors *,
    const ModulePW::PW_Basis_K *,
    ModulePW::PW_Basis *,
    double *,
    double,
    bool,
    double,
    int,
    int,
    bool,
    const CoulombParam &,
    const std::vector<std::vector<double>> &,
    const std::vector<std::vector<double>> &);
template void get_exx_stress_potential<float, base_device::DEVICE_CPU>(
    const K_Vectors *,
    const ModulePW::PW_Basis_K *,
    ModulePW::PW_Basis *,
    float *,
    double,
    bool,
    double,
    int,
    int,
    const CoulombParam &);
template void get_exx_stress_potential<double, base_device::DEVICE_CPU>(
    const K_Vectors *,
    const ModulePW::PW_Basis_K *,
    ModulePW::PW_Basis *,
    double *,
    double,
    bool,
    double,
    int,
    int,
    const CoulombParam &);
#if ((defined __CUDA) || (defined __ROCM))
template void get_exx_potential<float, base_device::DEVICE_GPU>(
    const K_Vectors *,
    const ModulePW::PW_Basis_K *,
    ModulePW::PW_Basis *,
    float *,
    double,
    bool,
    double,
    int,
    int,
    bool,
    const CoulombParam &,
    const std::vector<std::vector<double>> &,
    const std::vector<std::vector<double>> &);
template void get_exx_potential<double, base_device::DEVICE_GPU>(
    const K_Vectors *,
    const ModulePW::PW_Basis_K *,
    ModulePW::PW_Basis *,
    double *,
    double,
    bool,
    double,
    int,
    int,
    bool,
    const CoulombParam &,
    const std::vector<std::vector<double>> &,
    const std::vector<std::vector<double>> &);
template void get_exx_stress_potential<float, base_device::DEVICE_GPU>(
    const K_Vectors *,
    const ModulePW::PW_Basis_K *,
    ModulePW::PW_Basis *,
    float *,
    double,
    bool,
    double,
    int,
    int,
    const CoulombParam &);
template void get_exx_stress_potential<double, base_device::DEVICE_GPU>(
    const K_Vectors *,
    const ModulePW::PW_Basis_K *,
    ModulePW::PW_Basis *,
    double *,
    double,
    bool,
    double,
    int,
    int,
    const CoulombParam &);
#endif
} // namespace hamilt
