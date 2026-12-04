static char help[] = "Solves a 3D linear elasticity contact problem with Tresca friction using QPCQUADRATIC.\n\
Primal problem on [0,Lx] x [0,Ly] x [0,Lz]:\n\
  min_u 1/2 u'*K*u - f'*u + sum_i psi_i * ||T_i u||_2   s.t. u = 0 on x=0, u_z = 0 on z=0.\n\
The tangential friction functional is dualized via QPSetDualQPC() into a dual problem\n\
with separable 2D disk constraints ||tau_i||_2 <= psi_i (QPCQUADRATIC).\n\
Input parameters include:\n\
  -Lx <val>, -Ly <val>, -Lz <val> : brick dimensions (default 2.0, 1.0, 0.25)\n\
  -nx <n>, -ny <n>, -nz <n>       : element counts in x, y, z (default 6, 3, 2)\n\
  -E <val>, -nu <val>             : Young's modulus and Poisson ratio (default 2e5, 0.33)\n\
  -fx <val>, -fy <val>, -fz <val> : surface traction on x=Lx (default 450, 0, 0)\n\
  -psi <val>                      : Tresca friction bound per unit area (default 100)\n\
  -dir_in_hess <bool>             : eliminate Dirichlet DOFs in K (true) or via BE (false)\n\
  -view_summary <bool>            : print displacement norm and stick/slip node counts\n";

#include <permonqps.h>
#include <petscdmda.h>

static PetscErrorCode ComputeHexElasticityStiffness(PetscReal hx, PetscReal hy, PetscReal hz, PetscReal E, PetscReal nu, PetscScalar Ke[24 * 24])
{
  const PetscReal gp = 1.0 / PetscSqrtReal(3.0);
  PetscReal       mu, kappa, lam, c11, c12, detJ;
  PetscReal       C[6][6];
  PetscInt        qx, qy, qz, a, i, j, k;

  PetscFunctionBeginUser;
  mu    = E / (2.0 * (1.0 + nu));
  kappa = E / (3.0 * (1.0 - 2.0 * nu));
  lam   = kappa - (2.0 / 3.0) * mu;
  c11   = lam + 2.0 * mu;
  c12   = lam;

  PetscCall(PetscArrayzero(&C[0][0], 36));
  C[0][0] = c11;
  C[1][1] = c11;
  C[2][2] = c11;
  C[0][1] = c12;
  C[0][2] = c12;
  C[1][0] = c12;
  C[1][2] = c12;
  C[2][0] = c12;
  C[2][1] = c12;
  C[3][3] = mu;
  C[4][4] = mu;
  C[5][5] = mu;

  PetscCall(PetscArrayzero(Ke, 24 * 24));
  detJ = (hx * hy * hz) / 8.0;

  for (qz = 0; qz < 2; qz++) {
    PetscReal zeta = qz ? gp : -gp;

    for (qy = 0; qy < 2; qy++) {
      PetscReal eta = qy ? gp : -gp;

      for (qx = 0; qx < 2; qx++) {
        PetscReal xi = qx ? gp : -gp;
        PetscReal B[6][24], CB[6][24];

        PetscCall(PetscArrayzero(&B[0][0], 6 * 24));
        for (a = 0; a < 8; a++) {
          PetscReal sx   = (a % 2) ? 1.0 : -1.0;
          PetscReal sy   = ((a / 2) % 2) ? 1.0 : -1.0;
          PetscReal sz   = (a / 4) ? 1.0 : -1.0;
          PetscReal dNdx = (0.25 / hx) * sx * (1.0 + sy * eta) * (1.0 + sz * zeta);
          PetscReal dNdy = (0.25 / hy) * sy * (1.0 + sx * xi) * (1.0 + sz * zeta);
          PetscReal dNdz = (0.25 / hz) * sz * (1.0 + sx * xi) * (1.0 + sy * eta);
          PetscInt  col  = 3 * a;

          B[0][col]     = dNdx;
          B[1][col + 1] = dNdy;
          B[2][col + 2] = dNdz;
          B[3][col]     = dNdy;
          B[3][col + 1] = dNdx;
          B[4][col + 1] = dNdz;
          B[4][col + 2] = dNdy;
          B[5][col]     = dNdz;
          B[5][col + 2] = dNdx;
        }

        for (i = 0; i < 6; i++) {
          for (j = 0; j < 24; j++) {
            PetscReal s = 0.0;

            for (k = 0; k < 6; k++) s += C[i][k] * B[k][j];
            CB[i][j] = s;
          }
        }
        for (i = 0; i < 24; i++) {
          for (j = 0; j < 24; j++) {
            PetscReal s = 0.0;

            for (k = 0; k < 6; k++) s += B[k][i] * CB[k][j];
            Ke[i * 24 + j] += (PetscScalar)(s * detJ);
          }
        }
      }
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode AssembleElasticitySystem(DM da, PetscReal Lx, PetscReal Ly, PetscReal Lz, PetscInt nx, PetscInt ny, PetscInt nz, PetscReal E, PetscReal nu, PetscReal fx, PetscReal fy, PetscReal fz, Mat *K_out, Vec *f_out)
{
  PetscScalar Ke[24 * 24];
  PetscInt    xs, ys, zs, xm, ym, zm, i, j, k, v, d;
  PetscReal   hx = Lx / nx, hy = Ly / ny, hz = Lz / nz;
  Mat         K;
  Vec         f;

  PetscFunctionBeginUser;
  PetscCall(DMCreateMatrix(da, &K));
  PetscCall(MatSetOption(K, MAT_SYMMETRIC, PETSC_TRUE));
  PetscCall(DMCreateGlobalVector(da, &f));
  PetscCall(VecZeroEntries(f));

  PetscCall(ComputeHexElasticityStiffness(hx, hy, hz, E, nu, Ke));
  PetscCall(DMDAGetCorners(da, &xs, &ys, &zs, &xm, &ym, &zm));

  for (k = zs; k < zs + zm; k++) {
    if (k >= nz) continue;
    for (j = ys; j < ys + ym; j++) {
      if (j >= ny) continue;
      for (i = xs; i < xs + xm; i++) {
        MatStencil st[24];

        if (i >= nx) continue;
        for (v = 0; v < 8; v++) {
          PetscInt dx = v % 2;
          PetscInt dy = (v / 2) % 2;
          PetscInt dz = v / 4;

          for (d = 0; d < 3; d++) {
            st[3 * v + d].i = i + dx;
            st[3 * v + d].j = j + dy;
            st[3 * v + d].k = k + dz;
            st[3 * v + d].c = d;
          }
        }
        PetscCall(MatSetValuesStencil(K, 24, st, 24, st, Ke, ADD_VALUES));
      }
    }
  }
  PetscCall(MatAssemblyBegin(K, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(K, MAT_FINAL_ASSEMBLY));

  /* Assemble Neumann surface traction on right face x = Lx */
  {
    PetscScalar ****arr;

    PetscCall(DMDAVecGetArrayDOF(da, f, &arr));
    for (k = zs; k < zs + zm; k++) {
      PetscReal wz = (k == 0 || k == nz) ? 0.5 : 1.0;

      for (j = ys; j < ys + ym; j++) {
        PetscReal wy = (j == 0 || j == ny) ? 0.5 : 1.0;

        for (i = xs; i < xs + xm; i++) {
          if (i == nx) {
            PetscReal w = wy * hy * wz * hz;

            arr[k][j][i][0] += (PetscScalar)(w * fx);
            arr[k][j][i][1] += (PetscScalar)(w * fy);
            arr[k][j][i][2] += (PetscScalar)(w * fz);
          }
        }
      }
    }
    PetscCall(DMDAVecRestoreArrayDOF(da, f, &arr));
  }

  *K_out = K;
  *f_out = f;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode AssembleFrictionAndBoundaryConstraints(DM da, PetscInt nx, PetscInt ny, PetscInt nz, PetscReal hx, PetscReal hy, PetscReal psi_hat, PetscBool dir_in_hess, Mat K, Vec f, Mat *BE_out, Mat *BT_out, Vec *r_psi_out)
{
  MPI_Comm               comm;
  ISLocalToGlobalMapping ltog;
  const PetscInt        *gidx;
  PetscInt               xs, ys, zs, xm, ym, zm, gxs, gys, gzs, gxm, gym, gzm;
  PetscInt               i, j, k, d, n_loc, n_dir_loc = 0, n_contact_loc = 0;
  PetscInt               rstart, rend, row, cidx = 0;
  Mat                    BE = NULL, BT;
  Vec                    r_psi;

  PetscFunctionBeginUser;
  PetscCall(PetscObjectGetComm((PetscObject)da, &comm));
  PetscCall(DMDAGetCorners(da, &xs, &ys, &zs, &xm, &ym, &zm));
  PetscCall(DMDAGetGhostCorners(da, &gxs, &gys, &gzs, &gxm, &gym, &gzm));
  PetscCall(MatGetLocalSize(K, NULL, &n_loc));
  PetscCall(DMGetLocalToGlobalMapping(da, &ltog));
  PetscCall(ISLocalToGlobalMappingGetIndices(ltog, &gidx));

  /* Count owned Dirichlet DOFs (x=0 and z=0 normal u_z) and bottom tangential contact nodes (z=0, x>0) */
  for (k = zs; k < zs + zm; k++) {
    for (j = ys; j < ys + ym; j++) {
      for (i = xs; i < xs + xm; i++) {
        if (i == 0) n_dir_loc += 3;
        else if (k == 0) n_dir_loc += 1;
        if (k == 0 && i > 0) n_contact_loc++;
      }
    }
  }

  /* Apply Dirichlet & rigid-plane u_z=0 either by Hessian elimination or equality matrix BE */
  if (dir_in_hess) {
    PetscInt *dir_idx;
    IS        is_dir;
    Vec       x_zero;

    PetscCall(PetscMalloc1(n_dir_loc, &dir_idx));
    row = 0;
    for (k = zs; k < zs + zm; k++) {
      for (j = ys; j < ys + ym; j++) {
        for (i = xs; i < xs + xm; i++) {
          PetscInt lnode = ((k - gzs) * gym + (j - gys)) * gxm + (i - gxs);

          if (i == 0) {
            for (d = 0; d < 3; d++) dir_idx[row++] = gidx[3 * lnode + d];
          } else if (k == 0) {
            dir_idx[row++] = gidx[3 * lnode + 2];
          }
        }
      }
    }
    PetscCall(ISCreateGeneral(comm, n_dir_loc, dir_idx, PETSC_OWN_POINTER, &is_dir));
    PetscCall(VecDuplicate(f, &x_zero));
    PetscCall(VecZeroEntries(x_zero));
    PetscCall(MatZeroRowsColumnsIS(K, is_dir, 1.0, x_zero, f));
    PetscCall(VecDestroy(&x_zero));
    PetscCall(ISDestroy(&is_dir));
    PetscCall(MatSetOption(K, MAT_SYMMETRIC, PETSC_TRUE));
    PetscCall(MatSetOption(K, MAT_SPD, PETSC_TRUE));
  } else {
    PetscCall(MatCreateAIJ(comm, n_dir_loc, n_loc, PETSC_DECIDE, PETSC_DECIDE, 1, NULL, 0, NULL, &BE));
    PetscCall(MatGetOwnershipRange(BE, &rstart, &rend));
    row = rstart;
    for (k = zs; k < zs + zm; k++) {
      for (j = ys; j < ys + ym; j++) {
        for (i = xs; i < xs + xm; i++) {
          PetscInt lnode = ((k - gzs) * gym + (j - gys)) * gxm + (i - gxs);

          if (i == 0) {
            for (d = 0; d < 3; d++) {
              PetscCall(MatSetValue(BE, row, gidx[3 * lnode + d], 1.0, INSERT_VALUES));
              row++;
            }
          } else if (k == 0) {
            PetscCall(MatSetValue(BE, row, gidx[3 * lnode + 2], 1.0, INSERT_VALUES));
            row++;
          }
        }
      }
    }
    PetscCall(MatAssemblyBegin(BE, MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(BE, MAT_FINAL_ASSEMBLY));
  }

  /* Assemble tangential contact operator BT and nodal Tresca slip bounds psi = psi_hat * S */
  PetscCall(MatCreateAIJ(comm, 2 * n_contact_loc, n_loc, PETSC_DECIDE, PETSC_DECIDE, 1, NULL, 0, NULL, &BT));
  PetscCall(MatGetOwnershipRange(BT, &rstart, &rend));
  PetscCall(VecCreate(comm, &r_psi));
  PetscCall(VecSetSizes(r_psi, n_contact_loc, PETSC_DECIDE));
  PetscCall(VecSetFromOptions(r_psi));
  PetscCall(VecGetOwnershipRange(r_psi, &cidx, NULL));

  for (k = zs; k < zs + zm; k++) {
    if (k != 0) continue;
    for (j = ys; j < ys + ym; j++) {
      PetscReal wy = (j == 0 || j == ny) ? 0.5 : 1.0;

      for (i = xs; i < xs + xm; i++) {
        if (i > 0) {
          PetscReal wx    = (i == nx) ? 0.5 : 1.0;
          PetscReal area  = wx * hx * wy * hy;
          PetscInt  lnode = ((k - gzs) * gym + (j - gys)) * gxm + (i - gxs);

          PetscCall(MatSetValue(BT, rstart, gidx[3 * lnode], 1.0, INSERT_VALUES));
          PetscCall(MatSetValue(BT, rstart + 1, gidx[3 * lnode + 1], 1.0, INSERT_VALUES));
          PetscCall(VecSetValue(r_psi, cidx, (PetscScalar)(psi_hat * area), INSERT_VALUES));
          rstart += 2;
          cidx++;
        }
      }
    }
  }
  PetscCall(MatAssemblyBegin(BT, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(BT, MAT_FINAL_ASSEMBLY));
  PetscCall(VecAssemblyBegin(r_psi));
  PetscCall(VecAssemblyEnd(r_psi));

  PetscCall(ISLocalToGlobalMappingRestoreIndices(ltog, &gidx));
  *BE_out    = BE;
  *BT_out    = BT;
  *r_psi_out = r_psi;
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **args)
{
  MPI_Comm  comm;
  DM        da;
  Mat       K, BE = NULL, BT;
  Vec       f, u, r_psi, tau;
  QPC       qpc_friction;
  QP        qp;
  QPS       qps;
  PetscReal Lx = 2.0, Ly = 1.0, Lz = 0.25;
  PetscReal E = 2.0e5, nu = 0.33;
  PetscReal fx = 450.0, fy = 0.0, fz = 0.0;
  PetscReal psi_hat = 100.0;
  PetscInt  nx = 6, ny = 3, nz = 2;
  PetscBool dir_in_hess = PETSC_TRUE, view_summary = PETSC_FALSE, converged;

  PetscCall(PermonInitialize(&argc, &args, (char *)0, help));
  comm = PETSC_COMM_WORLD;
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-Lx", &Lx, NULL));
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-Ly", &Ly, NULL));
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-Lz", &Lz, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-nx", &nx, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-ny", &ny, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-nz", &nz, NULL));
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-E", &E, NULL));
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-nu", &nu, NULL));
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-fx", &fx, NULL));
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-fy", &fy, NULL));
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-fz", &fz, NULL));
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-psi", &psi_hat, NULL));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-dir_in_hess", &dir_in_hess, NULL));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-view_summary", &view_summary, NULL));

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
   * Discretize 3D brick on Q1 hexahedral DMDA mesh and assemble system
   * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  PetscCall(DMDACreate3d(comm, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DMDA_STENCIL_BOX, nx + 1, ny + 1, nz + 1, PETSC_DECIDE, PETSC_DECIDE, PETSC_DECIDE, 3, 1, NULL, NULL, NULL, &da));
  PetscCall(DMSetFromOptions(da));
  PetscCall(DMSetUp(da));

  PetscCall(AssembleElasticitySystem(da, Lx, Ly, Lz, nx, ny, nz, E, nu, fx, fy, fz, &K, &f));
  PetscCall(AssembleFrictionAndBoundaryConstraints(da, nx, ny, nz, Lx / nx, Ly / ny, psi_hat, dir_in_hess, K, f, &BE, &BT, &r_psi));

  PetscCall(VecDuplicate(f, &u));
  PetscCall(VecZeroEntries(u));

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
   * Setup primal QP with Tresca friction dual-QPC constraints
   * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  PetscCall(QPCCreateQuadratic(comm, NULL, r_psi, &qpc_friction));
  PetscCall(QPCreate(comm, &qp));
  PetscCall(QPSetOperator(qp, K));
  PetscCall(QPSetRhs(qp, f));
  PetscCall(QPSetInitialVector(qp, u));
  if (BE) PetscCall(QPSetEq(qp, BE, NULL));
  PetscCall(QPSetDualQPC(qp, BT, NULL, qpc_friction));

  /* Dualize primal friction problem to QP over QPCQUADRATIC */
  PetscCall(QPTDualize(qp, MAT_INV_MONOLITHIC, MAT_REG_NONE));
  PetscCall(QPSetFromOptions(qp));

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
   * Solve dual QP and recover primal displacement & friction multipliers
   * - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  PetscCall(QPSCreate(comm, &qps));
  PetscCall(QPSSetQP(qps, qp));
  PetscCall(QPSSetFromOptions(qps));
  PetscCall(QPSSolve(qps));

  PetscCall(QPIsSolved(qp, &converged));
  if (!converged) PetscCall(PetscPrintf(comm, "QPS did not converge!\n"));

  if (view_summary) {
    PetscReal          unorm;
    const PetscScalar *tau_a, *psi_a;
    PetscInt           m_loc, k, loc_counts[2] = {0, 0}, glob_counts[2] = {0, 0};

    PetscCall(VecNorm(u, NORM_2, &unorm));
    PetscCall(QPGetDualQPCMultiplier(qp, &tau));
    PetscCall(VecGetLocalSize(r_psi, &m_loc));
    PetscCall(VecGetArrayRead(tau, &tau_a));
    PetscCall(VecGetArrayRead(r_psi, &psi_a));
    for (k = 0; k < m_loc; k++) {
      PetscReal tx    = PetscRealPart(tau_a[2 * k]);
      PetscReal ty    = PetscRealPart(tau_a[2 * k + 1]);
      PetscReal tnorm = PetscSqrtReal(tx * tx + ty * ty);
      PetscReal bound = PetscRealPart(psi_a[k]);

      if (bound - tnorm <= 1.0e-3 * bound) loc_counts[1]++;
      else loc_counts[0]++;
    }
    PetscCall(VecRestoreArrayRead(tau, &tau_a));
    PetscCall(VecRestoreArrayRead(r_psi, &psi_a));
    PetscCallMPI(MPI_Allreduce(loc_counts, glob_counts, 2, MPIU_INT, MPI_SUM, comm));
    PetscCall(PetscPrintf(comm, "||u||_2 = %.6e, stick nodes = %" PetscInt_FMT ", slip nodes = %" PetscInt_FMT "\n", (double)unorm, glob_counts[0], glob_counts[1]));
  }

  PetscCall(QPSDestroy(&qps));
  PetscCall(QPDestroy(&qp));
  PetscCall(QPCDestroy(&qpc_friction));
  PetscCall(VecDestroy(&r_psi));
  PetscCall(VecDestroy(&u));
  PetscCall(VecDestroy(&f));
  PetscCall(MatDestroy(&BT));
  PetscCall(MatDestroy(&BE));
  PetscCall(MatDestroy(&K));
  PetscCall(DMDestroy(&da));
  PetscCall(PermonFinalize());
  return 0;
}

/*TEST
  testset:
    requires: mumps
    filter: grep -e CONVERGED -e "r =" -e "||u||_2"
    test:
      suffix: 1
      nsize: {{1 2}}
      args: -dir_in_hess true -qps_view_convergence -qp_chain_view_kkt -view_summary
    test:
      suffix: floating
      nsize: {{1 2}}
      args: -dir_in_hess false -qpt_dualize_Kplus_mp 1 -qps_divtol 1e8 -qps_view_convergence -qp_chain_view_kkt -view_summary
TEST*/
