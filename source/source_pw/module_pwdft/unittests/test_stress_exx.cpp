#include "source_base/constants.h"
#include "source_base/parallel_global.h"
#include "source_base/parallel_reduce.h"
#include "source_basis/module_pw/pw_basis_k.h"
#include "source_cell/klist.h"
#include "source_cell/unitcell.h"
#include "source_hamilt/module_xc/general_exx_info.h"
#include "source_psi/psi.h"
#include "source_pw/module_pwdft/op_pw_exx.h"
#include "source_pw/module_pwdft/stress_pw.h"

#include <cmath>
#include <complex>
#include <gtest/gtest.h>
#include <vector>

namespace
{

int process_count = 1;
int process_rank = 0;

class StressExxAccessor : public Stress_PW<double, base_device::DEVICE_CPU>
{
  public:
    using Stress_PW<double, base_device::DEVICE_CPU>::Stress_PW;
    using Stress_PW<double, base_device::DEVICE_CPU>::stress_exx;
};

class TestKVectors : public K_Vectors
{
  public:
    void set_is_mp_flag(const bool enabled)
    {
        this->is_mp = enabled;
    }
};

double to_kbar()
{
    return ModuleBase::RYDBERG_SI / std::pow(ModuleBase::BOHR_RADIUS_SI, 3) * 1.0e-8;
}

ModuleBase::Matrix3 strained_lattice(const ModuleBase::Matrix3& lattice,
                                      const int i,
                                      const int j,
                                      const double step)
{
    double strain[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    const double increment = (i == j) ? step : step / 2.0;
    strain[i][j] += increment;
    if (i != j)
    {
        strain[j][i] += increment;
    }
    const ModuleBase::Matrix3 deformation(strain[0][0], strain[0][1], strain[0][2],
                                          strain[1][0], strain[1][1], strain[1][2],
                                          strain[2][0], strain[2][1], strain[2][2]);
    const ModuleBase::Matrix3 transpose = deformation.Transpose();
    return lattice * transpose;
}

CoulombParam make_fock_param(const double alpha)
{
    CoulombParam param;
    param[Conv_Coulomb_Pot_K::Coulomb_Type::Fock] = {{{"alpha", std::to_string(alpha)}}};
    return param;
}

CoulombParam make_erfc_param(const double alpha, const double omega, const std::string& singularity)
{
    CoulombParam param;
    param[Conv_Coulomb_Pot_K::Coulomb_Type::Erfc] = {
        {{"alpha", std::to_string(alpha)},
         {"omega", std::to_string(omega)},
         {"singularity_correction", singularity}}};
    return param;
}

CoulombParam make_mixed_param(const double fock_alpha, const double erfc_alpha, const double omega)
{
    CoulombParam param;
    param[Conv_Coulomb_Pot_K::Coulomb_Type::Fock] = {{{"alpha", std::to_string(fock_alpha)}}};
    param[Conv_Coulomb_Pot_K::Coulomb_Type::Erfc] = {
        {{"alpha", std::to_string(erfc_alpha)},
         {"omega", std::to_string(omega)},
         {"singularity_correction", "gygi"}}};
    return param;
}

struct ExxSetup
{
    UnitCell ucell;
    TestKVectors kv;
    ModulePW::PW_Basis rhopw;
    ModulePW::PW_Basis_K wfcpw;
    int nx = 0;
    int ny = 0;
    int nz = 0;
    double ecutwfc = 10.0;
    double ecutrho = 40.0;

    void build(const ModuleBase::Matrix3& latvec, const bool fixed_grid)
    {
        ucell.lat0 = 1.8897261246;
        ucell.latvec = latvec;
        ucell.a1.set(latvec.e11, latvec.e12, latvec.e13);
        ucell.a2.set(latvec.e21, latvec.e22, latvec.e23);
        ucell.a3.set(latvec.e31, latvec.e32, latvec.e33);
        ucell.G = ucell.latvec.Inverse().Transpose();
        ucell.GGT = ucell.G * ucell.G.Transpose();
        ucell.omega = std::abs(ucell.latvec.Det()) * std::pow(ucell.lat0, 3);
        ucell.tpiba = ModuleBase::TWO_PI / ucell.lat0;
        ucell.tpiba2 = ucell.tpiba * ucell.tpiba;

        kv.set_spin_mult(1);
        kv.nmp[0] = 2;
        kv.nmp[1] = 2;
        kv.nmp[2] = 2;
        kv.set_is_mp_flag(true);
        const int nks = 8;
        kv.set_nks(nks);
        kv.set_nkstot(nks);
        kv.set_nkstot_nospin(nks);
        kv.kvec_d.resize(nks);
        kv.kvec_c.resize(nks);
        kv.wk.assign(nks, 2.0 / nks);
        int idx = 0;
        for (int i0 = 0; i0 < 2; ++i0)
        {
            for (int i1 = 0; i1 < 2; ++i1)
            {
                for (int i2 = 0; i2 < 2; ++i2)
                {
                    const ModuleBase::Vector3<double> kd(0.5 * i0, 0.5 * i1, 0.5 * i2);
                    kv.kvec_d[idx] = kd;
                    kv.kvec_c[idx] = kd * ucell.G;
                    ++idx;
                }
            }
        }
        int nkstot_arg = nks;
        kv.para_k.kinfo(nkstot_arg, 1, 0, process_rank, process_count, 1);

        rhopw.initmpi(process_count, process_rank, POOL_WORLD);
        wfcpw.initmpi(process_count, process_rank, POOL_WORLD);
        if (!fixed_grid)
        {
            rhopw.initgrids(ucell.lat0, ucell.latvec, ecutrho);
            nx = rhopw.nx;
            ny = rhopw.ny;
            nz = rhopw.nz;
        }
        else
        {
            rhopw.initgrids(ucell.lat0, ucell.latvec, nx, ny, nz);
        }
        rhopw.initparameters(false, ecutrho, 1, false);
        rhopw.setuptransform();
        rhopw.collect_local_pw();

        wfcpw.initgrids(ucell.lat0, ucell.latvec, rhopw.nx, rhopw.ny, rhopw.nz);
        wfcpw.initparameters(false, ecutwfc, nks, kv.kvec_d.data(), 1, false);
        wfcpw.setuptransform();
        wfcpw.collect_local_pw();
    }
};

// Build smooth, orthonormalizable 2-band plane-wave wavefunctions whose PW coefficients
// are fixed with respect to lattice strain so Hellmann-Feynman holds identically.
psi::Psi<std::complex<double>, base_device::DEVICE_CPU> make_smooth_psi(const ExxSetup& setup,
                                                                        const int nbands)
{
    const int nks = setup.wfcpw.nks;
    const int npwk_max = setup.wfcpw.npwk_max;
    const std::vector<int> ngk_vec(setup.wfcpw.npwk, setup.wfcpw.npwk + nks);
    psi::Psi<std::complex<double>, base_device::DEVICE_CPU> wfc(nks, nbands, npwk_max, ngk_vec, true);
    for (int ik = 0; ik < nks; ++ik)
    {
        const int npwk = setup.wfcpw.npwk[ik];
        for (int ib = 0; ib < nbands; ++ib)
        {
            std::complex<double>* ptr = &wfc(ik, ib, 0);
            double norm2_local = 0.0;
            for (int ig = 0; ig < npwk; ++ig)
            {
                const int idx = ig + ib * 3 + ik * 7;
                const double re = std::sin(0.37 * idx + 0.13 * (ib + 1)) / (1.0 + 0.15 * ig);
                const double im = std::cos(0.29 * idx - 0.19 * (ik + 1)) / (1.0 + 0.15 * ig);
                ptr[ig] = std::complex<double>(re, im);
                norm2_local += re * re + im * im;
            }
            Parallel_Reduce::reduce_all(norm2_local);
            const double inv_norm = 1.0 / std::sqrt(norm2_local);
            for (int ig = 0; ig < npwk; ++ig)
            {
                ptr[ig] *= inv_norm;
            }
            for (int ig = npwk; ig < npwk_max; ++ig)
            {
                ptr[ig] = std::complex<double>(0.0, 0.0);
            }
        }
    }
    return wfc;
}

double compute_exx_energy(ExxSetup& setup,
                          const psi::Psi<std::complex<double>, base_device::DEVICE_CPU>& wfc,
                          const ModuleBase::matrix& wg,
                          const General_Exx_Info& exx_info)
{
    const int nspin = setup.kv.para_k.nspin;
    const int my_pool = setup.kv.para_k.my_pool;
    std::vector<std::vector<double>> fock_div;
    std::vector<std::vector<double>> erfc_div;
    hamilt::cal_exx_divs(exx_info.coulomb_param,
                         setup.kv,
                         setup.wfcpw,
                         setup.rhopw,
                         setup.wfcpw.gk_ecut,
                         exx_info.ecut_exx,
                         exx_info.gamma_extrapolation,
                         setup.ucell.omega,
                         nspin,
                         process_rank,
                         my_pool,
                         &fock_div,
                         &erfc_div);

    const int nks = setup.wfcpw.nks;
    const int nbands = wfc.get_nbands();
    const double omega = setup.ucell.omega;
    const double omega_inv = 1.0 / omega;
    const double ggecut_exx = exx_info.ecut_exx / setup.ucell.tpiba2;

    std::vector<std::complex<double>> psi_nk_real(setup.wfcpw.nrxx);
    std::vector<std::complex<double>> psi_mq_real(setup.wfcpw.nrxx);
    std::vector<std::complex<double>> density_real(setup.rhopw.nrxx);
    std::vector<std::complex<double>> density_recip(setup.rhopw.npw);
    std::vector<double> pot(setup.rhopw.npw);

    double energy = 0.0;
    for (int ik = 0; ik < nks; ++ik)
    {
        for (int nb = 0; nb < nbands; ++nb)
        {
            if (wg(ik, nb) < 1e-12)
            {
                continue;
            }
            wfc.fix_kb(ik, nb);
            setup.wfcpw.recip2real(wfc.get_pointer(), psi_nk_real.data(), ik);
            for (int iq = 0; iq < nks; ++iq)
            {
                hamilt::get_exx_potential<double, base_device::DEVICE_CPU>(&setup.kv,
                                                                           &setup.wfcpw,
                                                                           &setup.rhopw,
                                                                           pot.data(),
                                                                           setup.ucell.tpiba,
                                                                           exx_info.gamma_extrapolation,
                                                                           omega,
                                                                           ik,
                                                                           iq,
                                                                           false,
                                                                           exx_info.coulomb_param,
                                                                           fock_div,
                                                                           erfc_div);
                for (int mb = 0; mb < nbands; ++mb)
                {
                    if (wg(iq, mb) < 1e-12)
                    {
                        continue;
                    }
                    wfc.fix_kb(iq, mb);
                    setup.wfcpw.recip2real(wfc.get_pointer(), psi_mq_real.data(), iq);
                    for (int ir = 0; ir < setup.rhopw.nrxx; ++ir)
                    {
                        density_real[ir] = psi_nk_real[ir] * std::conj(psi_mq_real[ir]) * omega_inv;
                    }
                    setup.rhopw.real2recip(density_real.data(), density_recip.data());

                    double sum_g = 0.0;
                    for (int ig = 0; ig < setup.rhopw.npw; ++ig)
                    {
                        if (setup.rhopw.gg[ig] > ggecut_exx)
                        {
                            continue;
                        }
                        const double den2 = std::norm(density_recip[ig]);
                        sum_g += den2 * pot[ig];
                    }
                    const double exx_weight = wg(ik, nb) * wg(iq, mb) / nks / setup.kv.wk[ik];
                    energy += 0.5 * exx_info.hybrid_alpha * omega * exx_weight * sum_g;
                }
            }
        }
    }
    Parallel_Reduce::reduce_all(energy);
    return energy;
}

class StressExxTest : public testing::Test
{
  protected:
    ModuleBase::Matrix3 base_lattice;
    ExxSetup setup;
    psi::Psi<std::complex<double>, base_device::DEVICE_CPU> wfc;
    ModuleBase::matrix wg;

    void SetUp() override
    {
        // Triclinic lattice so all 6 independent stress components are non-zero.
        base_lattice = ModuleBase::Matrix3(0.12, 2.75, 2.68, 2.72, -0.08, 2.70, 2.65, 2.78, 0.05);
        setup.build(base_lattice, false);
        const int nbands = 2;
        wfc = make_smooth_psi(setup, nbands);
        wg.create(setup.wfcpw.nks, nbands);
        for (int ik = 0; ik < setup.wfcpw.nks; ++ik)
        {
            wg(ik, 0) = setup.kv.wk[ik];
            wg(ik, 1) = 0.4 * setup.kv.wk[ik];
        }
    }

    void verify_against_fd(const General_Exx_Info& exx_info, const double tol_kbar)
    {
        StressExxAccessor stress(nullptr);
        ModuleBase::matrix analytic(3, 3);
        analytic.zero_out();
        stress.stress_exx(analytic, wg, &setup.rhopw, &setup.wfcpw, &setup.kv, &wfc, setup.ucell, exx_info);

        const double omega0 = setup.ucell.omega;
        const double h = 1.0e-4;
        for (int i = 0; i < 3; ++i)
        {
            for (int j = i; j < 3; ++j)
            {
                EXPECT_DOUBLE_EQ(analytic(i, j), analytic(j, i));
                double energies[2] = {};
                for (int side = 0; side < 2; ++side)
                {
                    const double step = (side == 0) ? -h : h;
                    const ModuleBase::Matrix3 deformed = strained_lattice(base_lattice, i, j, step);
                    ExxSetup strained;
                    strained.nx = setup.nx;
                    strained.ny = setup.ny;
                    strained.nz = setup.nz;
                    strained.ecutwfc = setup.ecutwfc;
                    strained.ecutrho = setup.ecutrho;
                    strained.build(deformed, true);
                    energies[side] = compute_exx_energy(strained, wfc, wg, exx_info);
                }
                const double fd = -(energies[1] - energies[0]) / (2.0 * h * omega0);
                EXPECT_NEAR(analytic(i, j) * to_kbar(), fd * to_kbar(), tol_kbar) << i << "," << j;
            }
        }
    }
};

TEST_F(StressExxTest, FockGygiMatchesFiniteDifference)
{
    General_Exx_Info exx_info;
    exx_info.cal_exx = true;
    exx_info.hybrid_alpha = 0.25;
    exx_info.ecut_exx = setup.ecutrho;
    exx_info.coulomb_param = make_fock_param(1.0);

    exx_info.gamma_extrapolation = false;
    verify_against_fd(exx_info, 1.0e-3);

    exx_info.gamma_extrapolation = true;
    verify_against_fd(exx_info, 1.0e-3);
}

TEST_F(StressExxTest, ErfcLimitsAndGygiMatchFiniteDifference)
{
    General_Exx_Info exx_info;
    exx_info.cal_exx = true;
    exx_info.hybrid_alpha = 0.25;
    exx_info.ecut_exx = setup.ecutrho;

    exx_info.coulomb_param = make_erfc_param(1.0, 0.11, "limits");
    exx_info.gamma_extrapolation = false;
    verify_against_fd(exx_info, 1.0e-3);

    exx_info.coulomb_param = make_erfc_param(1.0, 0.11, "gygi");
    exx_info.gamma_extrapolation = true;
    verify_against_fd(exx_info, 1.0e-3);
}

TEST_F(StressExxTest, MultiKernelAndTruncatedEcutexxMatchFiniteDifference)
{
    General_Exx_Info exx_info;
    exx_info.cal_exx = true;
    exx_info.hybrid_alpha = 0.4;
    exx_info.ecut_exx = 24.0;
    exx_info.coulomb_param = make_mixed_param(0.5, 0.75, 0.2);
    exx_info.gamma_extrapolation = true;
    verify_against_fd(exx_info, 1.0e-3);
}

TEST_F(StressExxTest, ExxDivergenceStressMatchesFiniteDifference)
{
    const CoulombParam mixed = make_mixed_param(0.6, 0.8, 0.15);
    const double ggecut_exx = setup.ecutrho / setup.ucell.tpiba2;

    for (const bool gamma_extra : {false, true})
    {
        ModuleBase::matrix div_stress(3, 3);
        hamilt::exx_divergence_stress(&setup.kv,
                                      &setup.wfcpw,
                                      &setup.rhopw,
                                      setup.ucell.tpiba,
                                      ggecut_exx,
                                      gamma_extra,
                                      mixed,
                                      div_stress);
        const double h = 1.0e-4;
        for (int i = 0; i < 3; ++i)
        {
            for (int j = i; j < 3; ++j)
            {
                double e_div[2] = {};
                for (int side = 0; side < 2; ++side)
                {
                    const double step = (side == 0) ? -h : h;
                    const ModuleBase::Matrix3 deformed = strained_lattice(base_lattice, i, j, step);
                    ExxSetup strained;
                    strained.nx = setup.nx;
                    strained.ny = setup.ny;
                    strained.nz = setup.nz;
                    strained.ecutwfc = setup.ecutwfc;
                    strained.ecutrho = setup.ecutrho;
                    strained.build(deformed, true);

                    // For a uniform MP mesh the per-k divergence correction is
                    // k-independent, so the ik=0 entry represents every target.
                    std::vector<std::vector<double>> fock_div;
                    std::vector<std::vector<double>> erfc_div;
                    const int nspin = strained.kv.para_k.nspin;
                    const int my_pool = strained.kv.para_k.my_pool;
                    hamilt::cal_exx_divs(mixed,
                                         strained.kv,
                                         strained.wfcpw,
                                         strained.rhopw,
                                         strained.wfcpw.gk_ecut,
                                         setup.ecutrho,
                                         gamma_extra,
                                         strained.ucell.omega,
                                         nspin,
                                         process_rank,
                                         my_pool,
                                         &fock_div,
                                         &erfc_div);
                    const double d_fock = fock_div[0][0];
                    const double d_erfc = erfc_div[0][0];
                    // E_div_total ~ (0.6 * d_fock + 0.8 * d_erfc) / omega
                    e_div[side] = (0.6 * d_fock + 0.8 * d_erfc) / strained.ucell.omega;
                }
                const double fd = -(e_div[1] - e_div[0]) / (2.0 * h * setup.ucell.omega);
                const double analytic = div_stress(i, j) / (setup.ucell.omega * setup.ucell.omega);
                EXPECT_NEAR(analytic * to_kbar(), fd * to_kbar(), 1.0e-3) << gamma_extra << ":" << i << "," << j;
            }
        }
    }
}

} // namespace

int main(int argc, char** argv)
{
    int threads = 1;
    Parallel_Global::read_pal_param(argc, argv, process_count, threads, process_rank);
    int bnd_size = 1;
    int bnd_rank = 0;
    int bnd_group = 0;
    int pool_size = 1;
    int pool_rank = 0;
    int pool = 0;
    Parallel_Global::init_pools(process_count, process_rank, 1, 1,
                               bnd_size, bnd_rank, bnd_group, pool_size, pool_rank, pool);
    GRID_WORLD = MPI_COMM_NULL;
    DIAG_WORLD = MPI_COMM_NULL;
    testing::InitGoogleTest(&argc, argv);
    const int result = RUN_ALL_TESTS();
    Parallel_Global::finalize_mpi();
    return result;
}
