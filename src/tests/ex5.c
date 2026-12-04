/* Test QPCQUADRATIC */
#include <permonqpc.h>

static PetscErrorCode CheckVecClose(Vec a, Vec b, PetscReal tol, const char *label)
{
  Vec       diff;
  PetscReal norm;

  PetscFunctionBeginUser;
  PetscCall(VecDuplicate(a, &diff));
  PetscCall(VecWAXPY(diff, -1.0, b, a));
  PetscCall(VecNorm(diff, NORM_INFINITY, &norm));
  PetscCheck(norm <= tol, PetscObjectComm((PetscObject)a), PETSC_ERR_PLIB, "%s mismatch: ||a - b||_inf = %g > %g", label, (double)norm, (double)tol);
  PetscCall(VecDestroy(&diff));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TestQuadraticAllConstrained(MPI_Comm comm)
{
  QPC             qpc;
  Vec             r, r_get, l, x, Px, Px_exp, d, g, gf, gc, gf_exp, gc_exp, gr, gr_exp, hx, hx_exp;
  const QPCType   type;
  PetscInt        M = 4, m, rstart, i, bs, ncons;
  PetscMPIInt     size;
  PetscBool       flg;
  PetscReal       alpha, alpha_exp, tol = 100.0 * PETSC_MACHINE_EPSILON;
  PetscScalar     dot;
  PetscViewer     aviewer;
  const PetscReal r_vals[4]     = {2.0, 2.0, 3.0, 0.0};
  const PetscReal x_init[8]     = {0.6, 0.8, 2.0, 0.0, 3.0, 4.0, 1.0, -1.0};
  const PetscReal hx_vals[4]    = {-3.0, 0.0, 16.0, 2.0};
  const PetscReal px_vals[8]    = {0.6, 0.8, 2.0, 0.0, 1.8, 2.4, 0.0, 0.0};
  const PetscReal d_vals[8]     = {-1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0};
  const PetscReal g_vals[8]     = {1.0, -2.0, -3.0, 4.0, 3.0, 4.0, 5.0, -6.0};
  const PetscReal gf_vals[8]    = {1.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  const PetscReal gc_vals[8]    = {0.0, 0.0, 0.0, 4.0, 3.0, 4.0, 0.0, 0.0};
  const PetscReal gr_vals_a2[8] = {0.58, -0.56, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  const PetscReal l_vals[4]     = {0.0, 1.5, 0.0, 0.0};

  PetscFunctionBeginUser;
  PetscCallMPI(MPI_Comm_size(comm, &size));
  PetscCheck(M % size == 0, comm, PETSC_ERR_ARG_SIZ, "Number of MPI ranks (%d) must divide %" PetscInt_FMT, size, M);
  m = M / size;

  PetscCall(VecCreateMPI(comm, m, M, &r));
  PetscCall(VecGetOwnershipRange(r, &rstart, NULL));
  for (i = 0; i < m; i++) PetscCall(VecSetValue(r, rstart + i, r_vals[rstart + i], INSERT_VALUES));
  PetscCall(VecAssemblyBegin(r));
  PetscCall(VecAssemblyEnd(r));

  PetscCall(QPCCreateQuadratic(comm, NULL, r, &qpc));
  PetscCall(QPCGetType(qpc, &type));
  PetscCall(PetscStrcmp(type, QPCQUADRATIC, &flg));
  PetscCheck(flg, comm, PETSC_ERR_PLIB, "Unexpected QPC type: %s", type);

  PetscCall(QPCGetBlockSize(qpc, &bs));
  PetscCheck(bs == 2, comm, PETSC_ERR_PLIB, "Expected block size 2, got %" PetscInt_FMT, bs);
  PetscCall(QPCIsLinear(qpc, &flg));
  PetscCheck(!flg, comm, PETSC_ERR_PLIB, "QPCQUADRATIC must not be linear");
  PetscCall(QPCIsSubsymmetric(qpc, &flg));
  PetscCheck(flg, comm, PETSC_ERR_PLIB, "QPCQUADRATIC must be subsymmetric");
  PetscCall(QPCGetNumberOfConstraints(qpc, &ncons));
  PetscCheck(ncons == M, comm, PETSC_ERR_PLIB, "Expected %" PetscInt_FMT " constraints, got %" PetscInt_FMT, M, ncons);

  PetscCall(QPCQuadraticGet(qpc, &r_get));
  PetscCheck(r_get == r, comm, PETSC_ERR_PLIB, "QPCQuadraticGet() returned unexpected vector");
  PetscCall(QPCQuadraticGetMultipliers(qpc, &l));
  PetscCall(VecIsInvalidated(l, &flg));
  PetscCheck(flg, comm, PETSC_ERR_PLIB, "Multipliers should be initially invalidated");

  /* Re-setting with same r must remain safe */
  PetscCall(QPCQuadraticSet(qpc, r));
  PetscCall(QPCQuadraticGetMultipliers(qpc, &l));

  PetscCall(VecCreateMPI(comm, 2 * m, 2 * M, &x));
  PetscCall(VecDuplicate(x, &Px));
  PetscCall(VecDuplicate(x, &Px_exp));
  PetscCall(VecDuplicate(x, &d));
  PetscCall(VecDuplicate(x, &g));
  PetscCall(VecDuplicate(x, &gf));
  PetscCall(VecDuplicate(x, &gc));
  PetscCall(VecDuplicate(x, &gf_exp));
  PetscCall(VecDuplicate(x, &gc_exp));
  PetscCall(VecDuplicate(x, &gr));
  PetscCall(VecDuplicate(x, &gr_exp));
  PetscCall(VecDuplicate(r, &hx_exp));

  for (i = 0; i < m; i++) {
    PetscInt gi = rstart + i;

    PetscCall(VecSetValue(hx_exp, gi, hx_vals[gi], INSERT_VALUES));
    PetscCall(VecSetValue(x, 2 * gi, x_init[2 * gi], INSERT_VALUES));
    PetscCall(VecSetValue(x, 2 * gi + 1, x_init[2 * gi + 1], INSERT_VALUES));
    PetscCall(VecSetValue(Px_exp, 2 * gi, px_vals[2 * gi], INSERT_VALUES));
    PetscCall(VecSetValue(Px_exp, 2 * gi + 1, px_vals[2 * gi + 1], INSERT_VALUES));
    PetscCall(VecSetValue(d, 2 * gi, d_vals[2 * gi], INSERT_VALUES));
    PetscCall(VecSetValue(d, 2 * gi + 1, d_vals[2 * gi + 1], INSERT_VALUES));
    PetscCall(VecSetValue(g, 2 * gi, g_vals[2 * gi], INSERT_VALUES));
    PetscCall(VecSetValue(g, 2 * gi + 1, g_vals[2 * gi + 1], INSERT_VALUES));
    PetscCall(VecSetValue(gf_exp, 2 * gi, gf_vals[2 * gi], INSERT_VALUES));
    PetscCall(VecSetValue(gf_exp, 2 * gi + 1, gf_vals[2 * gi + 1], INSERT_VALUES));
    PetscCall(VecSetValue(gc_exp, 2 * gi, gc_vals[2 * gi], INSERT_VALUES));
    PetscCall(VecSetValue(gc_exp, 2 * gi + 1, gc_vals[2 * gi + 1], INSERT_VALUES));
    PetscCall(VecSetValue(gr_exp, 2 * gi, gr_vals_a2[2 * gi], INSERT_VALUES));
    PetscCall(VecSetValue(gr_exp, 2 * gi + 1, gr_vals_a2[2 * gi + 1], INSERT_VALUES));
  }
  PetscCall(VecAssemblyBegin(hx_exp));
  PetscCall(VecAssemblyEnd(hx_exp));
  PetscCall(VecAssemblyBegin(x));
  PetscCall(VecAssemblyEnd(x));
  PetscCall(VecAssemblyBegin(Px_exp));
  PetscCall(VecAssemblyEnd(Px_exp));
  PetscCall(VecAssemblyBegin(d));
  PetscCall(VecAssemblyEnd(d));
  PetscCall(VecAssemblyBegin(g));
  PetscCall(VecAssemblyEnd(g));
  PetscCall(VecAssemblyBegin(gf_exp));
  PetscCall(VecAssemblyEnd(gf_exp));
  PetscCall(VecAssemblyBegin(gc_exp));
  PetscCall(VecAssemblyEnd(gc_exp));
  PetscCall(VecAssemblyBegin(gr_exp));
  PetscCall(VecAssemblyEnd(gr_exp));

  /* Constraint function h(x) */
  PetscCall(QPCGetConstraintFunction(qpc, x, &hx));
  PetscCall(CheckVecClose(hx, hx_exp, tol, "QPCGetConstraintFunction"));
  PetscCall(QPCRestoreConstraintFunction(qpc, x, &hx));

  /* Out-of-place and in-place projection */
  PetscCall(QPCProject(qpc, x, Px));
  PetscCall(CheckVecClose(Px, Px_exp, tol, "QPCProject out-of-place"));
  PetscCall(QPCProject(qpc, x, x));
  PetscCall(CheckVecClose(x, Px_exp, tol, "QPCProject in-place"));

  /* QPCFeas: axis-aligned direction with non-unit radius + parallel min */
  PetscCall(QPCFeas(qpc, x, d, &alpha));
  alpha_exp = PetscSqrtReal(3.36) - 0.6;
  PetscCheck(PetscAbsReal(alpha - alpha_exp) <= tol, comm, PETSC_ERR_PLIB, "QPCFeas mismatch: got %g, expected %g", (double)alpha, (double)alpha_exp);

  /* QPCFeas: tangent direction on boundary block 1 -> alpha == 0 */
  PetscCall(VecZeroEntries(d));
  if (rstart <= 1 && 1 < rstart + m) PetscCall(VecSetValue(d, 3, 1.0, INSERT_VALUES));
  PetscCall(VecAssemblyBegin(d));
  PetscCall(VecAssemblyEnd(d));
  PetscCall(QPCFeas(qpc, x, d, &alpha));
  PetscCheck(PetscAbsReal(alpha) <= tol, comm, PETSC_ERR_PLIB, "QPCFeas tangent expected 0, got %g", (double)alpha);

  /* QPCFeas: outward direction on boundary block 1 -> alpha == 0 */
  PetscCall(VecZeroEntries(d));
  if (rstart <= 1 && 1 < rstart + m) PetscCall(VecSetValue(d, 2, -1.0, INSERT_VALUES));
  PetscCall(VecAssemblyBegin(d));
  PetscCall(VecAssemblyEnd(d));
  PetscCall(QPCFeas(qpc, x, d, &alpha));
  PetscCheck(PetscAbsReal(alpha) <= tol, comm, PETSC_ERR_PLIB, "QPCFeas outward expected 0, got %g", (double)alpha);

  /* QPCFeas: zero direction -> PETSC_INFINITY */
  PetscCall(VecZeroEntries(d));
  PetscCall(QPCFeas(qpc, x, d, &alpha));
  PetscCheck(alpha >= PETSC_INFINITY, comm, PETSC_ERR_PLIB, "QPCFeas zero direction expected inf, got %g", (double)alpha);

  /* QPCGrads */
  PetscCall(QPCGrads(qpc, x, g, gf, gc));
  PetscCall(CheckVecClose(gf, gf_exp, tol, "QPCGrads gf"));
  PetscCall(CheckVecClose(gc, gc_exp, tol, "QPCGrads gc"));
  PetscCall(VecDot(gf, gc, &dot));
  PetscCheck(PetscAbsScalar(dot) <= tol, comm, PETSC_ERR_PLIB, "gf and gc must be orthogonal, got %g", (double)PetscAbsScalar(dot));

  /* QPCGradReduced: violating step (alpha = 2.0) and interior step (alpha = 0.1) */
  PetscCall(QPCGradReduced(qpc, x, gf, 2.0, gr));
  PetscCall(CheckVecClose(gr, gr_exp, tol, "QPCGradReduced alpha=2.0"));
  PetscCall(QPCGradReduced(qpc, x, gf, 0.1, gr));
  PetscCall(CheckVecClose(gr, gf_exp, tol, "QPCGradReduced alpha=0.1"));

  /* QPCView (into ASCII viewer on /dev/null so output is rank-count independent) */
  PetscCall(PetscViewerASCIIOpen(comm, "/dev/null", &aviewer));
  PetscCall(QPCView(qpc, aviewer));
  PetscCall(PetscViewerDestroy(&aviewer));

  /* QPCViewKKT with invalidated multipliers, then with valid multipliers */
  PetscCall(QPCViewKKT(qpc, x, 1.0, PETSC_VIEWER_STDOUT_WORLD));
  for (i = 0; i < m; i++) PetscCall(VecSetValue(l, rstart + i, l_vals[rstart + i], INSERT_VALUES));
  PetscCall(VecAssemblyBegin(l));
  PetscCall(VecAssemblyEnd(l));
  PetscCall(QPCViewKKT(qpc, x, 1.0, PETSC_VIEWER_STDOUT_WORLD));

  /* Polymorphic QPC ops: MultipliersValid, Duplicate, Scale, Filter, Shift (zero), ComputeMultipliers, AddLagrangianGradient, ScaleMultipliers */
  {
    QPC       qpc_dup;
    Vec       r_dup, l_dup, zero_shift, grad_r, grad_exp;
    PetscBool valid, avail;
    char      kkt_name[128] = "g";

    PetscCall(QPCMultipliersValid(qpc, &valid));
    PetscCheck(valid, comm, PETSC_ERR_PLIB, "Expected valid multipliers");
    PetscCall(QPCDuplicate(qpc, &qpc_dup));
    PetscCall(QPCMultipliersValid(qpc_dup, &valid));
    PetscCheck(!valid, comm, PETSC_ERR_PLIB, "Duplicated QPC should have invalidated multipliers");

    PetscCall(QPCScale(qpc_dup, 2.0));
    PetscCall(QPCQuadraticGet(qpc_dup, &r_dup));
    PetscCall(VecScale(r_dup, 0.5));
    PetscCall(CheckVecClose(r_dup, r, tol, "QPCDuplicate+QPCScale"));

    PetscCall(QPCFilter(qpc_dup, 0.0));
    PetscCall(VecDuplicate(x, &zero_shift));
    PetscCall(VecZeroEntries(zero_shift));
    PetscCall(QPCShift(qpc_dup, zero_shift));

    /* Compute multipliers from g = -2*l*x on active block 1 (x=(2,0), l=1.5 => g=(-6,0)) */
    PetscCall(VecDuplicate(x, &grad_r));
    PetscCall(VecDuplicate(x, &grad_exp));
    PetscCall(VecZeroEntries(grad_r));
    if (rstart <= 1 && 1 < rstart + m) PetscCall(VecSetValue(grad_r, 2, -6.0, INSERT_VALUES));
    PetscCall(VecAssemblyBegin(grad_r));
    PetscCall(VecAssemblyEnd(grad_r));
    PetscCall(QPCComputeMultipliers(qpc_dup, x, grad_r));
    PetscCall(QPCMultipliersValid(qpc_dup, &valid));
    PetscCheck(valid, comm, PETSC_ERR_PLIB, "Expected valid multipliers after QPCComputeMultipliers");
    PetscCall(QPCQuadraticGetMultipliers(qpc_dup, &l_dup));
    PetscCall(CheckVecClose(l_dup, l, tol, "QPCComputeMultipliers"));

    /* AddLagrangianGradient should cancel grad_r to 0 */
    PetscCall(VecZeroEntries(grad_exp));
    PetscCall(QPCAddLagrangianGradient(qpc_dup, x, grad_r, kkt_name, sizeof(kkt_name), &avail));
    PetscCheck(avail, comm, PETSC_ERR_PLIB, "Expected avail=PETSC_TRUE from QPCAddLagrangianGradient");
    PetscCall(CheckVecClose(grad_r, grad_exp, tol, "QPCAddLagrangianGradient"));

    /* ScaleMultipliers with scale_A = 2.0 should halve l */
    PetscCall(QPCScaleMultipliers(qpc_dup, qpc, 2.0, 5.0));
    PetscCall(VecScale(l_dup, 0.5));
    PetscCall(CheckVecClose(l, l_dup, tol, "QPCScaleMultipliers"));

    PetscCall(VecDestroy(&zero_shift));
    PetscCall(VecDestroy(&grad_r));
    PetscCall(VecDestroy(&grad_exp));
    PetscCall(QPCDestroy(&qpc_dup));
  }

  PetscCall(VecDestroy(&r));
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&Px));
  PetscCall(VecDestroy(&Px_exp));
  PetscCall(VecDestroy(&d));
  PetscCall(VecDestroy(&g));
  PetscCall(VecDestroy(&gf));
  PetscCall(VecDestroy(&gc));
  PetscCall(VecDestroy(&gf_exp));
  PetscCall(VecDestroy(&gc_exp));
  PetscCall(VecDestroy(&gr));
  PetscCall(VecDestroy(&gr_exp));
  PetscCall(VecDestroy(&hx_exp));
  PetscCall(QPCDestroy(&qpc));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TestQuadraticWithIS(MPI_Comm comm)
{
  QPC         qpc;
  IS          is;
  Vec         r, x, Px, Px_exp, d, g, gf, gc, gf_exp, gc_exp, gr, gr_exp;
  PetscInt    M = 4, m, rstart, i, ncons, *idx;
  PetscMPIInt size;
  PetscReal   alpha, tol = 100.0 * PETSC_MACHINE_EPSILON;

  PetscFunctionBeginUser;
  PetscCallMPI(MPI_Comm_size(comm, &size));
  m = M / size;

  PetscCall(VecCreateMPI(comm, m, M, &r));
  PetscCall(VecSet(r, 1.0));
  PetscCall(VecGetOwnershipRange(r, &rstart, NULL));

  /* Full vector has 3 entries per block: (c0, c1, unconstrained) */
  PetscCall(PetscMalloc1(2 * m, &idx));
  for (i = 0; i < m; i++) {
    PetscInt gi = rstart + i;

    idx[2 * i]     = 3 * gi;
    idx[2 * i + 1] = 3 * gi + 1;
  }
  PetscCall(ISCreateGeneral(comm, 2 * m, idx, PETSC_OWN_POINTER, &is));
  PetscCall(QPCCreateQuadratic(comm, is, r, &qpc));
  PetscCall(QPCGetNumberOfConstraints(qpc, &ncons));
  PetscCheck(ncons == M, comm, PETSC_ERR_PLIB, "Expected %" PetscInt_FMT " constraints with IS, got %" PetscInt_FMT, M, ncons);

  PetscCall(VecCreateMPI(comm, 3 * m, 3 * M, &x));
  PetscCall(VecDuplicate(x, &Px));
  PetscCall(VecDuplicate(x, &Px_exp));
  PetscCall(VecDuplicate(x, &d));
  PetscCall(VecDuplicate(x, &g));
  PetscCall(VecDuplicate(x, &gf));
  PetscCall(VecDuplicate(x, &gc));
  PetscCall(VecDuplicate(x, &gf_exp));
  PetscCall(VecDuplicate(x, &gc_exp));
  PetscCall(VecDuplicate(x, &gr));
  PetscCall(VecDuplicate(x, &gr_exp));

  for (i = 0; i < m; i++) {
    PetscInt gi = rstart + i;

    /* Constrained pair (3, 4) -> projects to (0.6, 0.8); unconstrained entry 10.0 stays unchanged */
    PetscCall(VecSetValue(x, 3 * gi, 3.0, INSERT_VALUES));
    PetscCall(VecSetValue(x, 3 * gi + 1, 4.0, INSERT_VALUES));
    PetscCall(VecSetValue(x, 3 * gi + 2, 10.0, INSERT_VALUES));

    PetscCall(VecSetValue(Px_exp, 3 * gi, 0.6, INSERT_VALUES));
    PetscCall(VecSetValue(Px_exp, 3 * gi + 1, 0.8, INSERT_VALUES));
    PetscCall(VecSetValue(Px_exp, 3 * gi + 2, 10.0, INSERT_VALUES));

    /* Direction on unconstrained entry only -> alpha = inf; constrained pair inward -> alpha = 2.0 */
    PetscCall(VecSetValue(d, 3 * gi, 0.6, INSERT_VALUES));
    PetscCall(VecSetValue(d, 3 * gi + 1, 0.8, INSERT_VALUES));
    PetscCall(VecSetValue(d, 3 * gi + 2, 100.0, INSERT_VALUES));

    /* Gradient at active (0.6, 0.8): g_constr = (-0.6, -0.8) has g^T n = -1 < 0 => gc=0, gf=0; unconstrained g = 7.0 stays in gf */
    PetscCall(VecSetValue(g, 3 * gi, -0.6, INSERT_VALUES));
    PetscCall(VecSetValue(g, 3 * gi + 1, -0.8, INSERT_VALUES));
    PetscCall(VecSetValue(g, 3 * gi + 2, 7.0, INSERT_VALUES));

    PetscCall(VecSetValue(gf_exp, 3 * gi, 0.0, INSERT_VALUES));
    PetscCall(VecSetValue(gf_exp, 3 * gi + 1, 0.0, INSERT_VALUES));
    PetscCall(VecSetValue(gf_exp, 3 * gi + 2, 7.0, INSERT_VALUES));

    PetscCall(VecSetValue(gc_exp, 3 * gi, 0.0, INSERT_VALUES));
    PetscCall(VecSetValue(gc_exp, 3 * gi + 1, 0.0, INSERT_VALUES));
    PetscCall(VecSetValue(gc_exp, 3 * gi + 2, 0.0, INSERT_VALUES));

    PetscCall(VecSetValue(gr_exp, 3 * gi, 0.0, INSERT_VALUES));
    PetscCall(VecSetValue(gr_exp, 3 * gi + 1, 0.0, INSERT_VALUES));
    PetscCall(VecSetValue(gr_exp, 3 * gi + 2, 7.0, INSERT_VALUES));
  }
  PetscCall(VecAssemblyBegin(x));
  PetscCall(VecAssemblyEnd(x));
  PetscCall(VecAssemblyBegin(Px_exp));
  PetscCall(VecAssemblyEnd(Px_exp));
  PetscCall(VecAssemblyBegin(d));
  PetscCall(VecAssemblyEnd(d));
  PetscCall(VecAssemblyBegin(g));
  PetscCall(VecAssemblyEnd(g));
  PetscCall(VecAssemblyBegin(gf_exp));
  PetscCall(VecAssemblyEnd(gf_exp));
  PetscCall(VecAssemblyBegin(gc_exp));
  PetscCall(VecAssemblyEnd(gc_exp));
  PetscCall(VecAssemblyBegin(gr_exp));
  PetscCall(VecAssemblyEnd(gr_exp));

  PetscCall(QPCProject(qpc, x, Px));
  PetscCall(CheckVecClose(Px, Px_exp, tol, "QPCProject with IS"));
  PetscCall(QPCFeas(qpc, Px, d, &alpha));
  PetscCheck(PetscAbsReal(alpha - 2.0) <= tol, comm, PETSC_ERR_PLIB, "QPCFeas with IS expected 2.0, got %g", (double)alpha);
  PetscCall(QPCGrads(qpc, Px, g, gf, gc));
  PetscCall(CheckVecClose(gf, gf_exp, tol, "QPCGrads gf with IS"));
  PetscCall(CheckVecClose(gc, gc_exp, tol, "QPCGrads gc with IS"));
  PetscCall(QPCGradReduced(qpc, Px, gf, 1.0, gr));
  PetscCall(CheckVecClose(gr, gr_exp, tol, "QPCGradReduced with IS"));

  PetscCall(ISDestroy(&is));
  PetscCall(VecDestroy(&r));
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&Px));
  PetscCall(VecDestroy(&Px_exp));
  PetscCall(VecDestroy(&d));
  PetscCall(VecDestroy(&g));
  PetscCall(VecDestroy(&gf));
  PetscCall(VecDestroy(&gc));
  PetscCall(VecDestroy(&gf_exp));
  PetscCall(VecDestroy(&gc_exp));
  PetscCall(VecDestroy(&gr));
  PetscCall(VecDestroy(&gr_exp));
  PetscCall(QPCDestroy(&qpc));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TestQuadraticShiftedAndSupportFunction(MPI_Comm comm)
{
  QPC             qpc, qpc_dup, qpc_box;
  Vec             r, c_get, shift, c_exp, x, Px, Px_exp, d, g, gf, gc, gf_exp, gc_exp, gr, gr_exp, hx, hx_exp, l, v;
  Vec             lb, ub, vbox;
  PetscInt        M = 4, m, rstart, i;
  PetscMPIInt     size;
  PetscReal       alpha, alpha_exp, sigma, sigma_exp, tol = 100.0 * PETSC_MACHINE_EPSILON;
  PetscBool       avail;
  char            kkt_name[128] = "g";
  const PetscReal r_vals[4]     = {2.0, 2.0, 3.0, 1.0};
  const PetscReal sh_vals[2]    = {10.0, -5.0};
  const PetscReal v_vals[8]     = {3.0, 4.0, -6.0, 8.0, 0.0, 0.0, 1.0, 0.0};

  PetscFunctionBeginUser;
  PetscCallMPI(MPI_Comm_size(comm, &size));
  m = M / size;

  PetscCall(VecCreateMPI(comm, m, M, &r));
  PetscCall(VecGetOwnershipRange(r, &rstart, NULL));
  for (i = 0; i < m; i++) PetscCall(VecSetValue(r, rstart + i, r_vals[rstart + i], INSERT_VALUES));
  PetscCall(VecAssemblyBegin(r));
  PetscCall(VecAssemblyEnd(r));

  PetscCall(QPCCreateQuadratic(comm, NULL, r, &qpc));
  PetscCall(QPCQuadraticGetCenter(qpc, &c_get));
  PetscCheck(!c_get, comm, PETSC_ERR_PLIB, "Initial center should be NULL");

  PetscCall(VecCreateMPI(comm, 2 * m, 2 * M, &shift));
  PetscCall(VecDuplicate(shift, &c_exp));
  PetscCall(VecDuplicate(shift, &x));
  PetscCall(VecDuplicate(shift, &Px));
  PetscCall(VecDuplicate(shift, &Px_exp));
  PetscCall(VecDuplicate(shift, &d));
  PetscCall(VecDuplicate(shift, &g));
  PetscCall(VecDuplicate(shift, &gf));
  PetscCall(VecDuplicate(shift, &gc));
  PetscCall(VecDuplicate(shift, &gf_exp));
  PetscCall(VecDuplicate(shift, &gc_exp));
  PetscCall(VecDuplicate(shift, &gr));
  PetscCall(VecDuplicate(shift, &gr_exp));
  PetscCall(VecDuplicate(shift, &v));
  PetscCall(VecDuplicate(r, &hx_exp));

  for (i = 0; i < m; i++) {
    PetscInt gi = rstart + i;

    PetscCall(VecSetValue(shift, 2 * gi, sh_vals[0], INSERT_VALUES));
    PetscCall(VecSetValue(shift, 2 * gi + 1, sh_vals[1], INSERT_VALUES));
    PetscCall(VecSetValue(c_exp, 2 * gi, -sh_vals[0], INSERT_VALUES));
    PetscCall(VecSetValue(c_exp, 2 * gi + 1, -sh_vals[1], INSERT_VALUES));
    PetscCall(VecSetValue(v, 2 * gi, v_vals[2 * gi], INSERT_VALUES));
    PetscCall(VecSetValue(v, 2 * gi + 1, v_vals[2 * gi + 1], INSERT_VALUES));
  }
  PetscCall(VecAssemblyBegin(shift));
  PetscCall(VecAssemblyEnd(shift));
  PetscCall(VecAssemblyBegin(c_exp));
  PetscCall(VecAssemblyEnd(c_exp));
  PetscCall(VecAssemblyBegin(v));
  PetscCall(VecAssemblyEnd(v));

  /* Unshifted support function: sum r_i * ||v_i|| = 2*5 + 2*10 + 3*0 + 1*1 = 31 */
  PetscCall(QPCSupportFunction(qpc, v, &sigma));
  PetscCheck(PetscAbsReal(sigma - 31.0) <= tol, comm, PETSC_ERR_PLIB, "Unshifted quadratic support function expected 31, got %g", (double)sigma);

  /* Apply nonzero shift: c = -shift */
  PetscCall(QPCShift(qpc, shift));
  PetscCall(QPCQuadraticGetCenter(qpc, &c_get));
  PetscCheck(c_get != NULL, comm, PETSC_ERR_PLIB, "Center after shift must not be NULL");
  PetscCall(CheckVecClose(c_get, c_exp, tol, "QPCShift nonzero center"));

  /* Shifted support function: sum (c_i' * v_i + r_i * ||v_i||) = 0 + 120 + 0 - 9 = 111 */
  PetscCall(QPCSupportFunction(qpc, v, &sigma));
  sigma_exp = 111.0;
  PetscCheck(PetscAbsReal(sigma - sigma_exp) <= tol, comm, PETSC_ERR_PLIB, "Shifted quadratic support function expected %g, got %g", (double)sigma_exp, (double)sigma);

  /* Check geometric operations around shifted center c:
     block 0: x - c = (0.6, 0.8), d = (-1, 0), g = (1, -2) => free, alpha_feas = sqrt(3.36) - 0.6
     block 1: x - c = (2.0, 0.0), r=2 (active), g = (-3, 4) => gf=(0,0), gc=(0,4)
     block 2: x - c = (3.0, 4.0), r=3 => Px - c = (1.8, 2.4)
     block 3: x - c = (1.0, 0.0), r=1 (active), g = (-2, 0) => gf=(0,0), gc=(0,0), l[3] = 1.0 */
  for (i = 0; i < m; i++) {
    PetscInt gi = rstart + i;

    if (gi == 0) {
      PetscCall(VecSetValue(x, 2 * gi, 0.6 - sh_vals[0], INSERT_VALUES));
      PetscCall(VecSetValue(x, 2 * gi + 1, 0.8 - sh_vals[1], INSERT_VALUES));
      PetscCall(VecSetValue(Px_exp, 2 * gi, 0.6 - sh_vals[0], INSERT_VALUES));
      PetscCall(VecSetValue(Px_exp, 2 * gi + 1, 0.8 - sh_vals[1], INSERT_VALUES));
      PetscCall(VecSetValue(hx_exp, gi, -3.0, INSERT_VALUES));
      PetscCall(VecSetValue(d, 2 * gi, -1.0, INSERT_VALUES));
      PetscCall(VecSetValue(g, 2 * gi, 1.0, INSERT_VALUES));
      PetscCall(VecSetValue(g, 2 * gi + 1, -2.0, INSERT_VALUES));
      PetscCall(VecSetValue(gf_exp, 2 * gi, 1.0, INSERT_VALUES));
      PetscCall(VecSetValue(gf_exp, 2 * gi + 1, -2.0, INSERT_VALUES));
      PetscCall(VecSetValue(gr_exp, 2 * gi, 0.58, INSERT_VALUES));
      PetscCall(VecSetValue(gr_exp, 2 * gi + 1, -0.56, INSERT_VALUES));
    } else if (gi == 1) {
      PetscCall(VecSetValue(x, 2 * gi, 2.0 - sh_vals[0], INSERT_VALUES));
      PetscCall(VecSetValue(x, 2 * gi + 1, -sh_vals[1], INSERT_VALUES));
      PetscCall(VecSetValue(Px_exp, 2 * gi, 2.0 - sh_vals[0], INSERT_VALUES));
      PetscCall(VecSetValue(Px_exp, 2 * gi + 1, -sh_vals[1], INSERT_VALUES));
      PetscCall(VecSetValue(hx_exp, gi, 0.0, INSERT_VALUES));
      PetscCall(VecSetValue(g, 2 * gi, -3.0, INSERT_VALUES));
      PetscCall(VecSetValue(g, 2 * gi + 1, 4.0, INSERT_VALUES));
      PetscCall(VecSetValue(gc_exp, 2 * gi + 1, 4.0, INSERT_VALUES));
    } else if (gi == 2) {
      PetscCall(VecSetValue(x, 2 * gi, 3.0 - sh_vals[0], INSERT_VALUES));
      PetscCall(VecSetValue(x, 2 * gi + 1, 4.0 - sh_vals[1], INSERT_VALUES));
      PetscCall(VecSetValue(Px_exp, 2 * gi, 1.8 - sh_vals[0], INSERT_VALUES));
      PetscCall(VecSetValue(Px_exp, 2 * gi + 1, 2.4 - sh_vals[1], INSERT_VALUES));
      PetscCall(VecSetValue(hx_exp, gi, 16.0, INSERT_VALUES));
      PetscCall(VecSetValue(g, 2 * gi, 3.0, INSERT_VALUES));
      PetscCall(VecSetValue(g, 2 * gi + 1, 4.0, INSERT_VALUES));
      PetscCall(VecSetValue(gc_exp, 2 * gi, 3.0, INSERT_VALUES));
      PetscCall(VecSetValue(gc_exp, 2 * gi + 1, 4.0, INSERT_VALUES));
    } else {
      PetscCall(VecSetValue(x, 2 * gi, 1.0 - sh_vals[0], INSERT_VALUES));
      PetscCall(VecSetValue(x, 2 * gi + 1, -sh_vals[1], INSERT_VALUES));
      PetscCall(VecSetValue(Px_exp, 2 * gi, 1.0 - sh_vals[0], INSERT_VALUES));
      PetscCall(VecSetValue(Px_exp, 2 * gi + 1, -sh_vals[1], INSERT_VALUES));
      PetscCall(VecSetValue(hx_exp, gi, 0.0, INSERT_VALUES));
      PetscCall(VecSetValue(g, 2 * gi, -2.0, INSERT_VALUES));
    }
  }
  PetscCall(VecAssemblyBegin(x));
  PetscCall(VecAssemblyEnd(x));
  PetscCall(VecAssemblyBegin(Px_exp));
  PetscCall(VecAssemblyEnd(Px_exp));
  PetscCall(VecAssemblyBegin(hx_exp));
  PetscCall(VecAssemblyEnd(hx_exp));
  PetscCall(VecAssemblyBegin(d));
  PetscCall(VecAssemblyEnd(d));
  PetscCall(VecAssemblyBegin(g));
  PetscCall(VecAssemblyEnd(g));
  PetscCall(VecAssemblyBegin(gf_exp));
  PetscCall(VecAssemblyEnd(gf_exp));
  PetscCall(VecAssemblyBegin(gc_exp));
  PetscCall(VecAssemblyEnd(gc_exp));
  PetscCall(VecAssemblyBegin(gr_exp));
  PetscCall(VecAssemblyEnd(gr_exp));

  PetscCall(QPCGetConstraintFunction(qpc, x, &hx));
  PetscCall(CheckVecClose(hx, hx_exp, tol, "Shifted QPCGetConstraintFunction"));
  PetscCall(QPCRestoreConstraintFunction(qpc, x, &hx));

  PetscCall(QPCProject(qpc, x, Px));
  PetscCall(CheckVecClose(Px, Px_exp, tol, "Shifted QPCProject"));
  PetscCall(QPCProject(qpc, x, x));
  PetscCall(CheckVecClose(x, Px_exp, tol, "Shifted QPCProject in-place"));

  PetscCall(QPCFeas(qpc, x, d, &alpha));
  alpha_exp = PetscSqrtReal(3.36) - 0.6;
  PetscCheck(PetscAbsReal(alpha - alpha_exp) <= tol, comm, PETSC_ERR_PLIB, "Shifted QPCFeas expected %g, got %g", (double)alpha_exp, (double)alpha);

  PetscCall(QPCGrads(qpc, x, g, gf, gc));
  PetscCall(CheckVecClose(gf, gf_exp, tol, "Shifted QPCGrads gf"));
  PetscCall(CheckVecClose(gc, gc_exp, tol, "Shifted QPCGrads gc"));

  PetscCall(QPCGradReduced(qpc, x, gf, 2.0, gr));
  PetscCall(CheckVecClose(gr, gr_exp, tol, "Shifted QPCGradReduced"));

  /* Shifted multipliers and AddLagrangianGradient on active block 3: g=(-2,0), x-c=(1,0) => l=1, grad_l = 2*1*(x-c) = (2,0) */
  PetscCall(VecZeroEntries(gr));
  if (rstart <= 3 && 3 < rstart + m) PetscCall(VecSetValue(gr, 6, -2.0, INSERT_VALUES));
  PetscCall(VecAssemblyBegin(gr));
  PetscCall(VecAssemblyEnd(gr));
  PetscCall(QPCComputeMultipliers(qpc, x, gr));
  PetscCall(QPCQuadraticGetMultipliers(qpc, &l));
  PetscCall(QPCAddLagrangianGradient(qpc, x, gr, kkt_name, sizeof(kkt_name), &avail));
  PetscCheck(avail, comm, PETSC_ERR_PLIB, "Shifted QPCAddLagrangianGradient failed");
  PetscCall(VecZeroEntries(Px));
  PetscCall(CheckVecClose(gr, Px, tol, "Shifted QPCComputeMultipliers+AddLagrangianGradient"));

  /* Duplicate + Scale on shifted QPC */
  PetscCall(QPCDuplicate(qpc, &qpc_dup));
  PetscCall(QPCScale(qpc_dup, 2.0));
  PetscCall(QPCQuadraticGetCenter(qpc_dup, &c_get));
  PetscCall(VecScale(c_exp, 2.0));
  PetscCall(CheckVecClose(c_get, c_exp, tol, "Shifted QPCDuplicate+QPCScale center"));
  PetscCall(QPCDestroy(&qpc_dup));

  /* QPCSupportFunction for QPCBOX */
  PetscCall(VecDuplicate(r, &lb));
  PetscCall(VecDuplicate(r, &ub));
  PetscCall(VecDuplicate(r, &vbox));
  PetscCall(VecSet(lb, -2.0));
  PetscCall(VecSet(ub, 3.0));
  PetscCall(VecSet(vbox, 1.0));
  if (rstart <= 1 && 1 < rstart + m) PetscCall(VecSetValue(vbox, 1, -2.0, INSERT_VALUES));
  PetscCall(VecAssemblyBegin(vbox));
  PetscCall(VecAssemblyEnd(vbox));
  PetscCall(QPCCreateBox(comm, NULL, lb, ub, &qpc_box));
  PetscCall(QPCSupportFunction(qpc_box, vbox, &sigma));
  /* 3 entries equal +1 (contributing 3 each) + 1 entry equals -2 (contributing -2 * (-2) = 4) => 13 */
  PetscCheck(PetscAbsReal(sigma - 13.0) <= tol, comm, PETSC_ERR_PLIB, "Box support function expected 13, got %g", (double)sigma);
  PetscCall(QPCDestroy(&qpc_box));

  /* One-sided box (ub = NULL => unbounded above for v > 0) */
  PetscCall(QPCCreateBox(comm, NULL, lb, NULL, &qpc_box));
  PetscCall(QPCSupportFunction(qpc_box, vbox, &sigma));
  PetscCheck(sigma >= PETSC_INFINITY, comm, PETSC_ERR_PLIB, "One-sided box support function expected inf, got %g", (double)sigma);
  PetscCall(QPCDestroy(&qpc_box));

  PetscCall(VecDestroy(&lb));
  PetscCall(VecDestroy(&ub));
  PetscCall(VecDestroy(&vbox));
  PetscCall(VecDestroy(&r));
  PetscCall(VecDestroy(&shift));
  PetscCall(VecDestroy(&c_exp));
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&Px));
  PetscCall(VecDestroy(&Px_exp));
  PetscCall(VecDestroy(&d));
  PetscCall(VecDestroy(&g));
  PetscCall(VecDestroy(&gf));
  PetscCall(VecDestroy(&gc));
  PetscCall(VecDestroy(&gf_exp));
  PetscCall(VecDestroy(&gc_exp));
  PetscCall(VecDestroy(&gr));
  PetscCall(VecDestroy(&gr_exp));
  PetscCall(VecDestroy(&v));
  PetscCall(VecDestroy(&hx_exp));
  PetscCall(QPCDestroy(&qpc));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **args)
{
  PetscFunctionBeginUser;
  PetscCall(PermonInitialize(&argc, &args, (char *)0, (char *)0));
  PetscCall(TestQuadraticAllConstrained(PETSC_COMM_WORLD));
  PetscCall(TestQuadraticWithIS(PETSC_COMM_WORLD));
  PetscCall(TestQuadraticShiftedAndSupportFunction(PETSC_COMM_WORLD));
  PetscCall(PermonFinalize());
  return 0;
}

/*TEST
  test:
    nsize: {{1 2 4}}
TEST*/
