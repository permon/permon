/* Test QP and QPSMPGP / QPSSMALXE with QPCQUADRATIC */
#include <permonqps.h>

static PetscErrorCode CreateTridiagSPD(MPI_Comm comm, PetscInt nloc, PetscInt N, Mat *A_out)
{
  Mat         A;
  PetscInt    rstart, rend, i, cols[3], ncols;
  PetscScalar vals[3];

  PetscFunctionBeginUser;
  PetscCall(MatCreate(comm, &A));
  PetscCall(MatSetSizes(A, nloc, nloc, N, N));
  PetscCall(MatSetFromOptions(A));
  PetscCall(MatSetUp(A));
  PetscCall(MatGetOwnershipRange(A, &rstart, &rend));
  for (i = rstart; i < rend; i++) {
    ncols = 0;
    if (i > 0) {
      cols[ncols] = i - 1;
      vals[ncols] = -1.0;
      ncols++;
    }
    cols[ncols] = i;
    vals[ncols] = 4.0;
    ncols++;
    if (i < N - 1) {
      cols[ncols] = i + 1;
      vals[ncols] = -1.0;
      ncols++;
    }
    PetscCall(MatSetValues(A, 1, &i, ncols, cols, vals, INSERT_VALUES));
  }
  PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
  *A_out = A;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VerifyQuadraticKKT(QP qp, PetscReal tol, const char *label)
{
  MPI_Comm    comm;
  QPC         qpc;
  Vec         x, b, grad_L, hx, l, o, t;
  PetscReal   normb, norm_stat, norm_prim, norm_dual, norm_comp;
  PetscScalar dot;
  PetscBool   valid, inv;
  char       *kkt_name = NULL, *substr = NULL;

  PetscFunctionBeginUser;
  PetscCall(PetscObjectGetComm((PetscObject)qp, &comm));
  PetscCall(QPGetSolutionVector(qp, &x));
  PetscCall(QPGetRhs(qp, &b));
  PetscCall(QPGetQPC(qp, &qpc));
  PetscCall(VecNorm(b, NORM_2, &normb));

  PetscCall(QPCMultipliersValid(qpc, &valid));
  PetscCheck(valid, comm, PETSC_ERR_PLIB, "%s: QPC multipliers must be valid after QPSSolve", label);

  /* Stationarity: ||A*x - b [+ BE'*lambda_E] + 2*lambda_q*x|| / ||b|| */
  PetscCall(VecDuplicate(x, &grad_L));
  PetscCall(QPComputeLagrangianGradient(qp, x, grad_L, &kkt_name));
  PetscCall(VecIsInvalidated(grad_L, &inv));
  PetscCheck(!inv, comm, PETSC_ERR_PLIB, "%s: Lagrangian gradient must be available", label);
  PetscCall(PetscStrstr(kkt_name, "2*lambda_q*x", &substr));
  PetscCheck(substr != NULL, comm, PETSC_ERR_PLIB, "%s: unexpected kkt_name '%s'", label, kkt_name);
  PetscCall(VecNorm(grad_L, NORM_2, &norm_stat));
  PetscCheck(norm_stat / normb <= tol, comm, PETSC_ERR_PLIB, "%s: stationarity residual %g > %g", label, (double)(norm_stat / normb), (double)tol);

  /* Primal feasibility, dual feasibility, complementarity */
  PetscCall(QPCGetConstraintFunction(qpc, x, &hx));
  PetscCall(QPCQuadraticGetMultipliers(qpc, &l));
  PetscCall(VecDuplicate(hx, &o));
  PetscCall(VecDuplicate(hx, &t));
  PetscCall(VecZeroEntries(o));

  PetscCall(VecPointwiseMax(t, hx, o));
  PetscCall(VecNorm(t, NORM_2, &norm_prim));
  PetscCheck(norm_prim <= tol, comm, PETSC_ERR_PLIB, "%s: primal violation %g > %g", label, (double)norm_prim, (double)tol);

  PetscCall(VecPointwiseMin(t, l, o));
  PetscCall(VecNorm(t, NORM_2, &norm_dual));
  PetscCheck(norm_dual <= tol, comm, PETSC_ERR_PLIB, "%s: dual violation %g > %g", label, (double)norm_dual, (double)tol);

  PetscCall(VecDot(l, hx, &dot));
  norm_comp = PetscAbsScalar(dot);
  PetscCheck(norm_comp <= tol * normb, comm, PETSC_ERR_PLIB, "%s: complementarity violation %g > %g", label, (double)norm_comp, (double)(tol * normb));

  PetscCall(QPCRestoreConstraintFunction(qpc, x, &hx));
  PetscCall(PetscFree(kkt_name));
  PetscCall(VecDestroy(&grad_L));
  PetscCall(VecDestroy(&o));
  PetscCall(VecDestroy(&t));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TestMPGPQuadraticAll(MPI_Comm comm)
{
  Mat             A;
  Vec             b, x, x_projcg, r, diff;
  QPC             qpc;
  QP              qp;
  QPS             qps;
  PetscInt        M = 4, m, rstart, i;
  PetscMPIInt     size;
  PetscBool       converged;
  PetscReal       norm_diff;
  PetscViewer     aviewer;
  const PetscReal r_vals[4]  = {1.0, 2.0, 1.5, 0.5};
  const PetscReal b_vals[8]  = {8.0, 4.0, 0.5, -0.5, -6.0, 5.0, 4.0, -3.0};
  const PetscReal x0_vals[8] = {1.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.5, 0.0};

  PetscFunctionBeginUser;
  PetscCallMPI(MPI_Comm_size(comm, &size));
  PetscCheck(M % size == 0, comm, PETSC_ERR_ARG_SIZ, "Number of MPI ranks (%d) must divide %" PetscInt_FMT, size, M);
  m = M / size;

  PetscCall(CreateTridiagSPD(comm, 2 * m, 2 * M, &A));
  PetscCall(VecCreateMPI(comm, m, M, &r));
  PetscCall(VecCreateMPI(comm, 2 * m, 2 * M, &b));
  PetscCall(VecDuplicate(b, &x));
  PetscCall(VecDuplicate(b, &x_projcg));
  PetscCall(VecGetOwnershipRange(r, &rstart, NULL));
  for (i = 0; i < m; i++) {
    PetscInt gi = rstart + i;

    PetscCall(VecSetValue(r, gi, r_vals[gi], INSERT_VALUES));
    PetscCall(VecSetValue(b, 2 * gi, b_vals[2 * gi], INSERT_VALUES));
    PetscCall(VecSetValue(b, 2 * gi + 1, b_vals[2 * gi + 1], INSERT_VALUES));
    PetscCall(VecSetValue(x, 2 * gi, x0_vals[2 * gi], INSERT_VALUES));
    PetscCall(VecSetValue(x, 2 * gi + 1, x0_vals[2 * gi + 1], INSERT_VALUES));
  }
  PetscCall(VecAssemblyBegin(r));
  PetscCall(VecAssemblyEnd(r));
  PetscCall(VecAssemblyBegin(b));
  PetscCall(VecAssemblyEnd(b));
  PetscCall(VecAssemblyBegin(x));
  PetscCall(VecAssemblyEnd(x));
  PetscCall(VecCopy(x, x_projcg));

  PetscCall(QPCCreateQuadratic(comm, NULL, r, &qpc));
  PetscCall(QPCreate(comm, &qp));
  PetscCall(QPSetOperator(qp, A));
  PetscCall(QPSetRhs(qp, b));
  PetscCall(QPSetInitialVector(qp, x));
  PetscCall(QPSetQPC(qp, qpc));

  /* Exercise QPView -> QPCView */
  PetscCall(PetscViewerASCIIOpen(comm, "/dev/null", &aviewer));
  PetscCall(QPView(qp, aviewer));
  PetscCall(PetscViewerDestroy(&aviewer));

  /* Solve with default QPSMPGP */
  PetscCall(QPSCreate(comm, &qps));
  PetscCall(QPSSetQP(qps, qp));
  PetscCall(QPSSetTolerances(qps, 1e-10, 1e-12, PETSC_DEFAULT, 2000));
  PetscCall(QPSSolve(qps));
  PetscCall(QPIsSolved(qp, &converged));
  PetscCheck(converged, comm, PETSC_ERR_NOT_CONVERGED, "TestMPGPQuadraticAll did not converge");
  PetscCall(VerifyQuadraticKKT(qp, 1e-6, "TestMPGPQuadraticAll"));
  PetscCall(QPSDestroy(&qps));
  PetscCall(QPDestroy(&qp));
  PetscCall(QPCDestroy(&qpc));

  /* Solve again with QPTNormalizeHessian (QPTScaleObjectiveByScalar) */
  PetscCall(QPCCreateQuadratic(comm, NULL, r, &qpc));
  PetscCall(QPCreate(comm, &qp));
  PetscCall(QPSetOperator(qp, A));
  PetscCall(QPSetRhs(qp, b));
  PetscCall(QPSetInitialVector(qp, x_projcg));
  PetscCall(QPSetQPC(qp, qpc));
  PetscCall(QPTNormalizeHessian(qp));

  PetscCall(QPSCreate(comm, &qps));
  PetscCall(QPSSetQP(qps, qp));
  PetscCall(QPSSetTolerances(qps, 1e-10, 1e-12, PETSC_DEFAULT, 2000));
  PetscCall(QPSSolve(qps));
  PetscCall(QPIsSolved(qp, &converged));
  PetscCheck(converged, comm, PETSC_ERR_NOT_CONVERGED, "TestMPGPQuadraticAll+NormalizeHessian did not converge");
  PetscCall(VerifyQuadraticKKT(qp, 1e-6, "TestMPGPQuadraticAll+NormalizeHessian"));

  PetscCall(VecDuplicate(x, &diff));
  PetscCall(VecWAXPY(diff, -1.0, x_projcg, x));
  PetscCall(VecNorm(diff, NORM_2, &norm_diff));
  PetscCheck(norm_diff <= 1e-6, comm, PETSC_ERR_PLIB, "Normalized and unnormalized solutions differ by %g", (double)norm_diff);

  PetscCall(VecDestroy(&diff));
  PetscCall(QPSDestroy(&qps));
  PetscCall(QPDestroy(&qp));
  PetscCall(QPCDestroy(&qpc));
  PetscCall(VecDestroy(&x_projcg));
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&b));
  PetscCall(VecDestroy(&r));
  PetscCall(MatDestroy(&A));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TestMPGPQuadraticWithIS(MPI_Comm comm)
{
  Mat         A;
  IS          is;
  Vec         b, x, r;
  QPC         qpc;
  QP          qp;
  QPS         qps;
  PetscInt    M = 4, m, rstart, i, *idx;
  PetscMPIInt size;
  PetscBool   converged;

  PetscFunctionBeginUser;
  PetscCallMPI(MPI_Comm_size(comm, &size));
  m = M / size;

  PetscCall(CreateTridiagSPD(comm, 3 * m, 3 * M, &A));
  PetscCall(VecCreateMPI(comm, m, M, &r));
  PetscCall(VecSet(r, 1.0));
  PetscCall(VecGetOwnershipRange(r, &rstart, NULL));

  PetscCall(PetscMalloc1(2 * m, &idx));
  PetscCall(VecCreateMPI(comm, 3 * m, 3 * M, &b));
  PetscCall(VecDuplicate(b, &x));
  PetscCall(VecZeroEntries(x));
  for (i = 0; i < m; i++) {
    PetscInt gi = rstart + i;

    idx[2 * i]     = 3 * gi;
    idx[2 * i + 1] = 3 * gi + 1;
    PetscCall(VecSetValue(b, 3 * gi, 6.0 * (gi % 2 ? -1.0 : 1.0), INSERT_VALUES));
    PetscCall(VecSetValue(b, 3 * gi + 1, 5.0, INSERT_VALUES));
    PetscCall(VecSetValue(b, 3 * gi + 2, 3.0, INSERT_VALUES));
  }
  PetscCall(VecAssemblyBegin(b));
  PetscCall(VecAssemblyEnd(b));
  PetscCall(ISCreateGeneral(comm, 2 * m, idx, PETSC_OWN_POINTER, &is));

  PetscCall(QPCCreateQuadratic(comm, is, r, &qpc));
  PetscCall(QPCreate(comm, &qp));
  PetscCall(QPSetOperator(qp, A));
  PetscCall(QPSetRhs(qp, b));
  PetscCall(QPSetInitialVector(qp, x));
  PetscCall(QPSetQPC(qp, qpc));

  PetscCall(QPSCreate(comm, &qps));
  PetscCall(QPSSetQP(qps, qp));
  PetscCall(QPSSetTolerances(qps, 1e-10, 1e-12, PETSC_DEFAULT, 2000));
  PetscCall(QPSSolve(qps));
  PetscCall(QPIsSolved(qp, &converged));
  PetscCheck(converged, comm, PETSC_ERR_NOT_CONVERGED, "TestMPGPQuadraticWithIS did not converge");
  PetscCall(VerifyQuadraticKKT(qp, 1e-6, "TestMPGPQuadraticWithIS"));

  PetscCall(QPSDestroy(&qps));
  PetscCall(QPDestroy(&qp));
  PetscCall(QPCDestroy(&qpc));
  PetscCall(ISDestroy(&is));
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&b));
  PetscCall(VecDestroy(&r));
  PetscCall(MatDestroy(&A));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TestSMALXEQuadratic(MPI_Comm comm)
{
  Mat             A, BE;
  Vec             b, x, r, bex;
  QPC             qpc;
  QP              qp;
  QPS             qps;
  PetscInt        M = 4, m, rstart, i, zero_row = 0;
  PetscMPIInt     size, rank;
  PetscBool       converged;
  PetscReal       norm_eq;
  const PetscReal r_vals[4] = {1.0, 1.5, 1.2, 0.8};
  const PetscReal b_vals[8] = {5.0, 3.0, -4.0, 2.0, 1.0, -1.0, -5.0, -2.0};

  PetscFunctionBeginUser;
  PetscCallMPI(MPI_Comm_size(comm, &size));
  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  m = M / size;

  PetscCall(CreateTridiagSPD(comm, 2 * m, 2 * M, &A));
  PetscCall(VecCreateMPI(comm, m, M, &r));
  PetscCall(VecCreateMPI(comm, 2 * m, 2 * M, &b));
  PetscCall(VecDuplicate(b, &x));
  PetscCall(VecZeroEntries(x));
  PetscCall(VecGetOwnershipRange(r, &rstart, NULL));
  for (i = 0; i < m; i++) {
    PetscInt gi = rstart + i;

    PetscCall(VecSetValue(r, gi, r_vals[gi], INSERT_VALUES));
    PetscCall(VecSetValue(b, 2 * gi, b_vals[2 * gi], INSERT_VALUES));
    PetscCall(VecSetValue(b, 2 * gi + 1, b_vals[2 * gi + 1], INSERT_VALUES));
  }
  PetscCall(VecAssemblyBegin(r));
  PetscCall(VecAssemblyEnd(r));
  PetscCall(VecAssemblyBegin(b));
  PetscCall(VecAssemblyEnd(b));

  /* Equality constraint: sum_j (-1)^j x_j = 0 (1 x 2*M matrix) */
  PetscCall(MatCreate(comm, &BE));
  PetscCall(MatSetSizes(BE, rank == 0 ? 1 : 0, 2 * m, 1, 2 * M));
  PetscCall(MatSetFromOptions(BE));
  PetscCall(MatSetUp(BE));
  if (rank == 0) {
    for (i = 0; i < 2 * M; i++) {
      PetscScalar v = (i % 2 == 0) ? 1.0 : -1.0;

      PetscCall(MatSetValues(BE, 1, &zero_row, 1, &i, &v, INSERT_VALUES));
    }
  }
  PetscCall(MatAssemblyBegin(BE, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(BE, MAT_FINAL_ASSEMBLY));

  PetscCall(QPCCreateQuadratic(comm, NULL, r, &qpc));
  PetscCall(QPCreate(comm, &qp));
  PetscCall(QPSetOperator(qp, A));
  PetscCall(QPSetRhs(qp, b));
  PetscCall(QPSetEq(qp, BE, NULL));
  PetscCall(QPSetInitialVector(qp, x));
  PetscCall(QPSetQPC(qp, qpc));

  PetscCall(QPSCreate(comm, &qps));
  PetscCall(QPSSetQP(qps, qp));
  PetscCall(QPSSetTolerances(qps, 1e-8, 1e-10, PETSC_DEFAULT, 2000));
  PetscCall(QPSSolve(qps));
  PetscCall(QPIsSolved(qp, &converged));
  PetscCheck(converged, comm, PETSC_ERR_NOT_CONVERGED, "TestSMALXEQuadratic did not converge");

  PetscCall(MatCreateVecs(BE, NULL, &bex));
  PetscCall(MatMult(BE, x, bex));
  PetscCall(VecNorm(bex, NORM_2, &norm_eq));
  PetscCheck(norm_eq <= 1e-6, comm, PETSC_ERR_PLIB, "TestSMALXEQuadratic equality residual %g > 1e-6", (double)norm_eq);
  PetscCall(VerifyQuadraticKKT(qp, 1e-5, "TestSMALXEQuadratic"));

  PetscCall(VecDestroy(&bex));
  PetscCall(QPSDestroy(&qps));
  PetscCall(QPDestroy(&qp));
  PetscCall(QPCDestroy(&qpc));
  PetscCall(MatDestroy(&BE));
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&b));
  PetscCall(VecDestroy(&r));
  PetscCall(MatDestroy(&A));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **args)
{
  PetscFunctionBeginUser;
  PetscCall(PermonInitialize(&argc, &args, (char *)0, (char *)0));
  PetscCall(TestMPGPQuadraticAll(PETSC_COMM_WORLD));
  PetscCall(TestMPGPQuadraticWithIS(PETSC_COMM_WORLD));
  PetscCall(TestSMALXEQuadratic(PETSC_COMM_WORLD));
  PetscCall(PermonFinalize());
  return 0;
}

/*TEST
  test:
    nsize: {{1 2 4}}
TEST*/
