#include <../src/qpc/impls/quadratic/qpcquadraticimpl.h>

static PetscErrorCode QPCSetUp_Quadratic(QPC qpc)
{
  QPC_Quadratic *ctx = (QPC_Quadratic *)qpc->data;
  PetscInt       r_loc, is_loc, c_loc;

  PetscFunctionBegin;
  PetscCheck(ctx->r, PetscObjectComm((PetscObject)qpc), PETSC_ERR_ORDER, "Radii vector r must be set with QPCQuadraticSet() before QPCSetUp()");
  PetscCall(VecGetLocalSize(ctx->r, &r_loc));
  if (qpc->is) {
    PetscCall(ISGetLocalSize(qpc->is, &is_loc));
    PetscCheck(is_loc == 2 * r_loc, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ, "Local size of constraint IS (%" PetscInt_FMT ") must be twice the local size of radii vector r (%" PetscInt_FMT ")", is_loc, r_loc);
  }
  if (ctx->c) {
    PetscCall(VecGetLocalSize(ctx->c, &c_loc));
    PetscCheck(c_loc == 2 * r_loc, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ, "Local size of center vector c (%" PetscInt_FMT ") must be twice the local size of radii vector r (%" PetscInt_FMT ")", c_loc, r_loc);
  }
  /* prepare lambdawork vector based on the layout of r */
  PetscCall(VecDuplicate(ctx->r, &qpc->lambdawork));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCGrads_Quadratic(QPC qpc, Vec x, Vec g, Vec gf, Vec gc)
{
  QPC_Quadratic     *ctx = (QPC_Quadratic *)qpc->data;
  const PetscScalar *x_a, *g_a, *r_a, *c_a = NULL;
  PetscScalar       *gf_a, *gc_a;
  PetscInt           n_local, m, i, idx0, idx1;
  PetscReal          dx0, dx1, r, norm_dx, n0, n1, g0, g1, gn;

  PetscFunctionBegin;
  PetscCall(VecGetLocalSize(x, &n_local));
  PetscCall(VecGetLocalSize(ctx->r, &m));
  PetscCheck(n_local == 2 * m, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ, "Local size of x (%" PetscInt_FMT ") must be twice the local size of radii vector r (%" PetscInt_FMT ")", n_local, m);

  PetscCall(VecGetArrayRead(x, &x_a));
  PetscCall(VecGetArrayRead(ctx->r, &r_a));
  if (ctx->c) PetscCall(VecGetArrayRead(ctx->c, &c_a));
  PetscCall(VecGetArray(gf, &gf_a));
  PetscCall(VecGetArray(gc, &gc_a));
  if (g == gf) g_a = gf_a;
  else PetscCall(VecGetArrayRead(g, &g_a));

  for (i = 0; i < m; i++) {
    idx0    = 2 * i;
    idx1    = 2 * i + 1;
    dx0     = PetscRealPart(x_a[idx0]) - (c_a ? PetscRealPart(c_a[idx0]) : 0.0);
    dx1     = PetscRealPart(x_a[idx1]) - (c_a ? PetscRealPart(c_a[idx1]) : 0.0);
    r       = PetscRealPart(r_a[i]);
    norm_dx = PetscSqrtReal(dx0 * dx0 + dx1 * dx1);

    if (r < PETSC_INFINITY && r - norm_dx <= qpc->astol) {
      /* active quadratic constraint */
      if (norm_dx > qpc->astol) {
        n0 = dx0 / norm_dx;
        n1 = dx1 / norm_dx;
        g0 = PetscRealPart(g_a[idx0]);
        g1 = PetscRealPart(g_a[idx1]);
        gn = g0 * n0 + g1 * n1;
        if (gn < 0.0) {
          gc_a[idx0] = g0 - gn * n0;
          gc_a[idx1] = g1 - gn * n1;
        } else {
          gc_a[idx0] = g_a[idx0];
          gc_a[idx1] = g_a[idx1];
        }
      } else {
        gc_a[idx0] = 0.0;
        gc_a[idx1] = 0.0;
      }
      gf_a[idx0] = 0.0;
      gf_a[idx1] = 0.0;
    } else {
      /* block is in FREE SET */
      gf_a[idx0] = g_a[idx0];
      gf_a[idx1] = g_a[idx1];
    }
  }

  if (g != gf) PetscCall(VecRestoreArrayRead(g, &g_a));
  PetscCall(VecRestoreArrayRead(x, &x_a));
  PetscCall(VecRestoreArrayRead(ctx->r, &r_a));
  if (ctx->c) PetscCall(VecRestoreArrayRead(ctx->c, &c_a));
  PetscCall(VecRestoreArray(gf, &gf_a));
  PetscCall(VecRestoreArray(gc, &gc_a));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCGradReduced_Quadratic(QPC qpc, Vec x, Vec gf, PetscReal alpha, Vec gr)
{
  QPC_Quadratic     *ctx = (QPC_Quadratic *)qpc->data;
  const PetscScalar *x_a, *gf_a, *r_a, *c_a = NULL;
  PetscScalar       *gr_a;
  PetscInt           n_local, m, i, idx0, idx1;
  PetscReal          dx0, dx1, dy0, dy1, r, norm_dy_sq, scale;

  PetscFunctionBegin;
  PetscCheck(alpha > 0.0, PetscObjectComm((PetscObject)qpc), PETSC_ERR_ARG_OUTOFRANGE, "Step length alpha must be positive, got %g", (double)alpha);
  PetscCall(VecGetLocalSize(x, &n_local));
  PetscCall(VecGetLocalSize(ctx->r, &m));
  PetscCheck(n_local == 2 * m, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ, "Local size of x (%" PetscInt_FMT ") must be twice the local size of radii vector r (%" PetscInt_FMT ")", n_local, m);

  PetscCall(VecGetArrayRead(x, &x_a));
  PetscCall(VecGetArrayRead(ctx->r, &r_a));
  if (ctx->c) PetscCall(VecGetArrayRead(ctx->c, &c_a));
  PetscCall(VecGetArray(gr, &gr_a));
  if (gf == gr) gf_a = gr_a;
  else PetscCall(VecGetArrayRead(gf, &gf_a));

  for (i = 0; i < m; i++) {
    idx0       = 2 * i;
    idx1       = 2 * i + 1;
    dx0        = PetscRealPart(x_a[idx0]) - (c_a ? PetscRealPart(c_a[idx0]) : 0.0);
    dx1        = PetscRealPart(x_a[idx1]) - (c_a ? PetscRealPart(c_a[idx1]) : 0.0);
    r          = PetscRealPart(r_a[i]);
    dy0        = dx0 - alpha * PetscRealPart(gf_a[idx0]);
    dy1        = dx1 - alpha * PetscRealPart(gf_a[idx1]);
    norm_dy_sq = dy0 * dy0 + dy1 * dy1;

    if (r < PETSC_INFINITY && norm_dy_sq > r * r) {
      scale      = r / PetscSqrtReal(norm_dy_sq);
      gr_a[idx0] = (dx0 - scale * dy0) / alpha;
      gr_a[idx1] = (dx1 - scale * dy1) / alpha;
    }
  }

  if (gf != gr) PetscCall(VecRestoreArrayRead(gf, &gf_a));
  PetscCall(VecRestoreArrayRead(x, &x_a));
  PetscCall(VecRestoreArrayRead(ctx->r, &r_a));
  if (ctx->c) PetscCall(VecRestoreArrayRead(ctx->c, &c_a));
  PetscCall(VecRestoreArray(gr, &gr_a));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCFeas_Quadratic(QPC qpc, Vec x, Vec d, PetscReal *alpha)
{
  QPC_Quadratic     *ctx = (QPC_Quadratic *)qpc->data;
  const PetscScalar *x_a, *d_a, *r_a, *c_a = NULL;
  PetscInt           n_local, m, i, idx0, idx1;
  PetscReal          alpha_temp = PETSC_INFINITY, alpha_i;
  PetscReal          dx0, dx1, d0, d1, r, a, b_half, c, sqrt_disc;

  PetscFunctionBegin;
  PetscCall(VecGetLocalSize(x, &n_local));
  PetscCall(VecGetLocalSize(ctx->r, &m));
  PetscCheck(n_local == 2 * m, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ, "Local size of x (%" PetscInt_FMT ") must be twice the local size of radii vector r (%" PetscInt_FMT ")", n_local, m);

  PetscCall(VecGetArrayRead(x, &x_a));
  PetscCall(VecGetArrayRead(d, &d_a));
  PetscCall(VecGetArrayRead(ctx->r, &r_a));
  if (ctx->c) PetscCall(VecGetArrayRead(ctx->c, &c_a));

  for (i = 0; i < m; i++) {
    /* intersection of ray x - alpha*d and circle ||y - c|| <= r:
       a*alpha^2 - 2*b_half*alpha + c <= 0 */
    r = PetscRealPart(r_a[i]);
    if (r >= PETSC_INFINITY) continue;

    idx0 = 2 * i;
    idx1 = 2 * i + 1;
    d0   = PetscRealPart(d_a[idx0]);
    d1   = PetscRealPart(d_a[idx1]);
    a    = d0 * d0 + d1 * d1;

    if (a > 0.0) {
      dx0    = PetscRealPart(x_a[idx0]) - (c_a ? PetscRealPart(c_a[idx0]) : 0.0);
      dx1    = PetscRealPart(x_a[idx1]) - (c_a ? PetscRealPart(c_a[idx1]) : 0.0);
      b_half = dx0 * d0 + dx1 * d1;
      c      = dx0 * dx0 + dx1 * dx1 - r * r;
      if (c > 0.0) c = 0.0;

      sqrt_disc = PetscSqrtReal(b_half * b_half - a * c);
      alpha_i   = (b_half >= 0.0) ? (b_half + sqrt_disc) / a : (-c) / (-b_half + sqrt_disc);
      if (alpha_i < alpha_temp) alpha_temp = alpha_i;
    }
  }

  PetscCall(VecRestoreArrayRead(x, &x_a));
  PetscCall(VecRestoreArrayRead(d, &d_a));
  PetscCall(VecRestoreArrayRead(ctx->r, &r_a));
  if (ctx->c) PetscCall(VecRestoreArrayRead(ctx->c, &c_a));

  *alpha = alpha_temp;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCQuadraticSet_Quadratic(QPC qpc, Vec r)
{
  QPC_Quadratic *ctx = (QPC_Quadratic *)qpc->data;

  PetscFunctionBegin;
  PetscCall(PetscObjectReference((PetscObject)r));
  PetscCall(VecDestroy(&ctx->r));
  PetscCall(VecDestroy(&ctx->c));
  PetscCall(VecDestroy(&ctx->l));
  ctx->r = r;
  PetscCall(VecDuplicate(r, &ctx->l));
  PetscCall(VecInvalidate(ctx->l));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCQuadraticGet_Quadratic(QPC qpc, Vec *r)
{
  QPC_Quadratic *ctx = (QPC_Quadratic *)qpc->data;

  PetscFunctionBegin;
  *r = ctx->r;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCQuadraticSetCenter_Quadratic(QPC qpc, Vec c)
{
  QPC_Quadratic *ctx = (QPC_Quadratic *)qpc->data;
  PetscInt       c_loc, r_loc;

  PetscFunctionBegin;
  if (c && ctx->r) {
    PetscCall(VecGetLocalSize(c, &c_loc));
    PetscCall(VecGetLocalSize(ctx->r, &r_loc));
    PetscCheck(c_loc == 2 * r_loc, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ, "Local size of center vector c (%" PetscInt_FMT ") must be twice the local size of radii vector r (%" PetscInt_FMT ")", c_loc, r_loc);
  }
  if (c) PetscCall(PetscObjectReference((PetscObject)c));
  PetscCall(VecDestroy(&ctx->c));
  ctx->c = c;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCQuadraticGetCenter_Quadratic(QPC qpc, Vec *c)
{
  QPC_Quadratic *ctx = (QPC_Quadratic *)qpc->data;

  PetscFunctionBegin;
  *c = ctx->c;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCQuadraticGetMultipliers_Quadratic(QPC qpc, Vec *l)
{
  QPC_Quadratic *ctx = (QPC_Quadratic *)qpc->data;

  PetscFunctionBegin;
  *l = ctx->l;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCIsLinear_Quadratic(QPC qpc, PetscBool *linear)
{
  PetscFunctionBegin;
  *linear = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCIsSubsymmetric_Quadratic(QPC qpc, PetscBool *subsymmetric)
{
  PetscFunctionBegin;
  *subsymmetric = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCGetBlockSize_Quadratic(QPC qpc, PetscInt *bs)
{
  PetscFunctionBegin;
  *bs = 2;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCGetNumberOfConstraints_Quadratic(QPC qpc, PetscInt *num)
{
  QPC_Quadratic *ctx = (QPC_Quadratic *)qpc->data;
  PetscInt       size, bs;

  PetscFunctionBegin;
  if (qpc->is) {
    /* IS is present, return the number of blocks in IS */
    PetscCall(ISGetSize(qpc->is, &size));
    PetscCall(QPCGetBlockSize(qpc, &bs));
    *num = size / bs;
  } else {
    /* IS is not present, all components are constrained */
    PetscCheck(ctx->r, PetscObjectComm((PetscObject)qpc), PETSC_ERR_ORDER, "Radii vector r must be set with QPCQuadraticSet() before QPCGetNumberOfConstraints()");
    PetscCall(VecGetSize(ctx->r, &size));
    *num = size;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCGetConstraintFunction_Quadratic(QPC qpc, Vec x, Vec *hx_out)
{
  QPC_Quadratic     *ctx = (QPC_Quadratic *)qpc->data;
  const PetscScalar *r_a, *x_a, *c_a = NULL;
  PetscScalar       *hx_a;
  PetscInt           m, n_local, i;
  PetscReal          dx0, dx1, r;

  PetscFunctionBegin;
  /* hx_i = (x_{2*i} - c_{2*i})^2 + (x_{2*i+1} - c_{2*i+1})^2 - r_i^2, i = 0,...,m-1 */
  PetscCall(VecGetLocalSize(qpc->lambdawork, &m));
  PetscCall(VecGetLocalSize(x, &n_local));
  PetscCheck(n_local == 2 * m, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ, "Local size of x (%" PetscInt_FMT ") must be twice the local size of radii vector r (%" PetscInt_FMT ")", n_local, m);

  PetscCall(VecGetArrayRead(x, &x_a));
  PetscCall(VecGetArray(qpc->lambdawork, &hx_a));
  PetscCall(VecGetArrayRead(ctx->r, &r_a));
  if (ctx->c) PetscCall(VecGetArrayRead(ctx->c, &c_a));

  for (i = 0; i < m; i++) {
    dx0     = PetscRealPart(x_a[2 * i]) - (c_a ? PetscRealPart(c_a[2 * i]) : 0.0);
    dx1     = PetscRealPart(x_a[2 * i + 1]) - (c_a ? PetscRealPart(c_a[2 * i + 1]) : 0.0);
    r       = PetscRealPart(r_a[i]);
    hx_a[i] = dx0 * dx0 + dx1 * dx1 - r * r;
  }

  PetscCall(VecRestoreArrayRead(x, &x_a));
  PetscCall(VecRestoreArray(qpc->lambdawork, &hx_a));
  PetscCall(VecRestoreArrayRead(ctx->r, &r_a));
  if (ctx->c) PetscCall(VecRestoreArrayRead(ctx->c, &c_a));

  *hx_out = qpc->lambdawork;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCProject_Quadratic(QPC qpc, Vec x, Vec Px)
{
  QPC_Quadratic     *ctx = (QPC_Quadratic *)qpc->data;
  const PetscScalar *r_a, *x_a, *c_a = NULL;
  PetscScalar       *Px_a;
  PetscReal          c0, c1, dx0, dx1, r, norm_sq, scale;
  PetscInt           n, m, i;

  PetscFunctionBegin;
  /* Euclidean projection onto the 2D disk: Px(I_i) = c_i + (r_i / ||x(I_i) - c_i||) * (x(I_i) - c_i) if ||x(I_i) - c_i|| > r_i */
  PetscCall(VecGetLocalSize(x, &n));
  PetscCall(VecGetLocalSize(ctx->r, &m));
  PetscCheck(n == 2 * m, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ, "Local size of x (%" PetscInt_FMT ") must be twice the local size of radii vector r (%" PetscInt_FMT ")", n, m);

  PetscCall(VecGetArrayRead(ctx->r, &r_a));
  if (ctx->c) PetscCall(VecGetArrayRead(ctx->c, &c_a));
  PetscCall(VecGetArray(Px, &Px_a));
  if (x == Px) x_a = Px_a;
  else PetscCall(VecGetArrayRead(x, &x_a));

  for (i = 0; i < m; i++) {
    c0      = c_a ? PetscRealPart(c_a[2 * i]) : 0.0;
    c1      = c_a ? PetscRealPart(c_a[2 * i + 1]) : 0.0;
    dx0     = PetscRealPart(x_a[2 * i]) - c0;
    dx1     = PetscRealPart(x_a[2 * i + 1]) - c1;
    r       = PetscRealPart(r_a[i]);
    norm_sq = dx0 * dx0 + dx1 * dx1;
    if (r < PETSC_INFINITY && norm_sq > r * r) {
      scale           = r / PetscSqrtReal(norm_sq);
      Px_a[2 * i]     = c0 + scale * dx0;
      Px_a[2 * i + 1] = c1 + scale * dx1;
    } else if (x != Px) {
      Px_a[2 * i]     = x_a[2 * i];
      Px_a[2 * i + 1] = x_a[2 * i + 1];
    }
  }

  if (x != Px) PetscCall(VecRestoreArrayRead(x, &x_a));
  PetscCall(VecRestoreArray(Px, &Px_a));
  if (ctx->c) PetscCall(VecRestoreArrayRead(ctx->c, &c_a));
  PetscCall(VecRestoreArrayRead(ctx->r, &r_a));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCView_Quadratic(QPC qpc, PetscViewer viewer)
{
  QPC_Quadratic *ctx = (QPC_Quadratic *)qpc->data;
  PetscBool      isascii;

  PetscFunctionBegin;
  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &isascii));
  if (isascii) {
    if (ctx->r) {
      PetscCall(PetscViewerASCIIPrintf(viewer, "r:\n"));
      PetscCall(PetscViewerASCIIPushTab(viewer));
      PetscCall(VecView(ctx->r, viewer));
      PetscCall(PetscViewerASCIIPopTab(viewer));
    }
    if (ctx->c) {
      PetscCall(PetscViewerASCIIPrintf(viewer, "c:\n"));
      PetscCall(PetscViewerASCIIPushTab(viewer));
      PetscCall(VecView(ctx->c, viewer));
      PetscCall(PetscViewerASCIIPopTab(viewer));
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCViewKKT_Quadratic(QPC qpc, Vec x, PetscReal normb, PetscViewer viewer)
{
  QPC_Quadratic *ctx = (QPC_Quadratic *)qpc->data;
  Vec            hx, o, t;
  PetscScalar    dot;
  PetscReal      norm;
  PetscBool      isascii, notavail;

  PetscFunctionBegin;
  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &isascii));
  if (isascii && ctx->r) {
    PetscCall(QPCGetConstraintFunction_Quadratic(qpc, x, &hx));
    PetscCall(VecDuplicate(hx, &o));
    PetscCall(VecDuplicate(hx, &t));

    /* primal feasibility: ||max(h(x), 0)|| */
    PetscCall(VecSet(o, 0.0));
    PetscCall(VecPointwiseMax(t, hx, o));
    PetscCall(VecNorm(t, NORM_2, &norm));
    PetscCall(PetscViewerASCIIPrintf(viewer, "r = ||max(h(x),0)||      = %.2e    r/||b|| = %.2e\n", (double)norm, (double)norm / (double)normb));

    PetscCall(VecIsInvalidated(ctx->l, &notavail));
    if (!notavail) {
      /* dual feasibility: lambda_q >= 0 => ||min(lambda_q, 0)|| */
      PetscCall(VecPointwiseMin(t, ctx->l, o));
      PetscCall(VecNorm(t, NORM_2, &norm));
      PetscCall(PetscViewerASCIIPrintf(viewer, "r = ||min(lambda_q,0)||  = %.2e    r/||b|| = %.2e\n", (double)norm, (double)norm / (double)normb));

      /* complementarity: |lambda_q' * h(x)| */
      PetscCall(VecCopy(hx, t));
      {
        PetscInt           i, m;
        PetscScalar       *t_a;
        const PetscScalar *r_a;

        PetscCall(VecGetLocalSize(t, &m));
        PetscCall(VecGetArray(t, &t_a));
        PetscCall(VecGetArrayRead(ctx->r, &r_a));
        for (i = 0; i < m; i++)
          if (PetscRealPart(r_a[i]) >= PETSC_INFINITY) t_a[i] = -1.0;
        PetscCall(VecRestoreArray(t, &t_a));
        PetscCall(VecRestoreArrayRead(ctx->r, &r_a));
      }
      PetscCall(VecDot(ctx->l, t, &dot));
      norm = PetscAbsScalar(dot);
      PetscCall(PetscViewerASCIIPrintf(viewer, "r = |lambda_q'*h(x)|     = %.2e    r/||b|| = %.2e\n", (double)norm, (double)norm / (double)normb));
    } else {
      PetscCall(PetscViewerASCIIPrintf(viewer, "r = ||min(lambda_q,0)||  not available\n"));
      PetscCall(PetscViewerASCIIPrintf(viewer, "r = |lambda_q'*h(x)|     not available\n"));
    }

    PetscCall(VecDestroy(&o));
    PetscCall(VecDestroy(&t));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCDuplicate_Quadratic(QPC qpc, QPC *newqpc)
{
  QPC_Quadratic *ctx = (QPC_Quadratic *)qpc->data;
  Vec            rnew, cnew;

  PetscFunctionBegin;
  PetscCheck(ctx->r, PetscObjectComm((PetscObject)qpc), PETSC_ERR_ORDER, "Radii vector r must be set with QPCQuadraticSet() before QPCDuplicate()");
  PetscCall(VecDuplicate(ctx->r, &rnew));
  PetscCall(VecCopy(ctx->r, rnew));
  PetscCall(QPCCreateQuadratic(PetscObjectComm((PetscObject)qpc), qpc->is, rnew, newqpc));
  PetscCall(VecDestroy(&rnew));
  if (ctx->c) {
    PetscCall(VecDuplicate(ctx->c, &cnew));
    PetscCall(VecCopy(ctx->c, cnew));
    PetscCall(QPCQuadraticSetCenter(*newqpc, cnew));
    PetscCall(VecDestroy(&cnew));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCFilter_Quadratic(QPC qpc, PetscReal tol)
{
  QPC_Quadratic *ctx = (QPC_Quadratic *)qpc->data;

  PetscFunctionBegin;
  if (ctx->r) PetscCall(VecFilter(ctx->r, tol));
  if (ctx->c) PetscCall(VecFilter(ctx->c, tol));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCShift_Quadratic(QPC qpc, Vec shift)
{
  QPC_Quadratic *ctx = (QPC_Quadratic *)qpc->data;
  PetscReal      norm;

  PetscFunctionBegin;
  if (!ctx->c) {
    PetscCall(VecNorm(shift, NORM_INFINITY, &norm));
    if (norm == 0.0) PetscFunctionReturn(PETSC_SUCCESS);
    PetscCall(VecDuplicate(shift, &ctx->c));
    PetscCall(VecCopy(shift, ctx->c));
    PetscCall(VecScale(ctx->c, -1.0));
  } else {
    PetscCall(VecAXPY(ctx->c, -1.0, shift));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCScale_Quadratic(QPC qpc, PetscScalar scale)
{
  QPC_Quadratic *ctx = (QPC_Quadratic *)qpc->data;

  PetscFunctionBegin;
  if (ctx->r) PetscCall(VecScaleSkipInf(ctx->r, PetscAbsReal(PetscRealPart(scale))));
  if (ctx->c) PetscCall(VecScale(ctx->c, scale));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCAddLagrangianGradient_Quadratic(QPC qpc, Vec x, Vec r, char kkt_name[], size_t kkt_name_len, PetscBool *avail)
{
  QPC_Quadratic     *ctx = (QPC_Quadratic *)qpc->data;
  const PetscScalar *x_a, *l_a, *c_a = NULL;
  PetscScalar       *r_a;
  PetscInt           n_local, m, i, idx0, idx1;
  PetscBool          inv;

  PetscFunctionBegin;
  if (kkt_name) PetscCall(PetscStrlcat(kkt_name, ctx->c ? " + 2*lambda_q*(x-c)" : " + 2*lambda_q*x", kkt_name_len));
  if (!ctx->l) {
    *avail = PETSC_FALSE;
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscCall(VecIsInvalidated(ctx->l, &inv));
  if (inv) {
    *avail = PETSC_FALSE;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscCall(VecGetLocalSize(x, &n_local));
  PetscCall(VecGetLocalSize(ctx->l, &m));
  PetscCheck(n_local == 2 * m, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ, "Local size of x (%" PetscInt_FMT ") must be twice the local size of multiplier vector l (%" PetscInt_FMT ")", n_local, m);

  PetscCall(VecGetArrayRead(ctx->l, &l_a));
  if (ctx->c) PetscCall(VecGetArrayRead(ctx->c, &c_a));
  PetscCall(VecGetArray(r, &r_a));
  if (x == r) x_a = r_a;
  else PetscCall(VecGetArrayRead(x, &x_a));

  for (i = 0; i < m; i++) {
    idx0 = 2 * i;
    idx1 = 2 * i + 1;
    r_a[idx0] += 2.0 * l_a[i] * (x_a[idx0] - (c_a ? c_a[idx0] : 0.0));
    r_a[idx1] += 2.0 * l_a[i] * (x_a[idx1] - (c_a ? c_a[idx1] : 0.0));
  }

  if (x != r) PetscCall(VecRestoreArrayRead(x, &x_a));
  PetscCall(VecRestoreArray(r, &r_a));
  if (ctx->c) PetscCall(VecRestoreArrayRead(ctx->c, &c_a));
  PetscCall(VecRestoreArrayRead(ctx->l, &l_a));
  *avail = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCComputeMultipliers_Quadratic(QPC qpc, Vec x, Vec g)
{
  QPC_Quadratic     *ctx = (QPC_Quadratic *)qpc->data;
  const PetscScalar *x_a, *g_a, *r_a, *c_a = NULL;
  PetscScalar       *l_a;
  PetscInt           n_local, m, i, idx0, idx1;
  PetscReal          dx0, dx1, g0, g1, r, norm_dx_sq, norm_dx;

  PetscFunctionBegin;
  PetscCheck(ctx->r && ctx->l, PetscObjectComm((PetscObject)qpc), PETSC_ERR_ORDER, "Radii vector r must be set with QPCQuadraticSet() before QPCComputeMultipliers()");
  PetscCall(VecGetLocalSize(x, &n_local));
  PetscCall(VecGetLocalSize(ctx->r, &m));
  PetscCheck(n_local == 2 * m, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ, "Local size of x (%" PetscInt_FMT ") must be twice the local size of radii vector r (%" PetscInt_FMT ")", n_local, m);

  PetscCall(VecGetArrayRead(x, &x_a));
  PetscCall(VecGetArrayRead(g, &g_a));
  PetscCall(VecGetArrayRead(ctx->r, &r_a));
  if (ctx->c) PetscCall(VecGetArrayRead(ctx->c, &c_a));
  PetscCall(VecGetArray(ctx->l, &l_a));

  for (i = 0; i < m; i++) {
    idx0       = 2 * i;
    idx1       = 2 * i + 1;
    dx0        = PetscRealPart(x_a[idx0]) - (c_a ? PetscRealPart(c_a[idx0]) : 0.0);
    dx1        = PetscRealPart(x_a[idx1]) - (c_a ? PetscRealPart(c_a[idx1]) : 0.0);
    r          = PetscRealPart(r_a[i]);
    norm_dx_sq = dx0 * dx0 + dx1 * dx1;
    norm_dx    = PetscSqrtReal(norm_dx_sq);

    if (r < PETSC_INFINITY && r - norm_dx <= qpc->astol && norm_dx > qpc->astol) {
      g0     = PetscRealPart(g_a[idx0]);
      g1     = PetscRealPart(g_a[idx1]);
      l_a[i] = PetscMax(-(g0 * dx0 + g1 * dx1) / (2.0 * norm_dx_sq), 0.0);
    } else {
      l_a[i] = 0.0;
    }
  }

  PetscCall(VecRestoreArrayRead(x, &x_a));
  PetscCall(VecRestoreArrayRead(g, &g_a));
  PetscCall(VecRestoreArrayRead(ctx->r, &r_a));
  if (ctx->c) PetscCall(VecRestoreArrayRead(ctx->c, &c_a));
  PetscCall(VecRestoreArray(ctx->l, &l_a));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCMultipliersValid_Quadratic(QPC qpc, PetscBool *valid)
{
  QPC_Quadratic *ctx = (QPC_Quadratic *)qpc->data;
  PetscBool      inv;

  PetscFunctionBegin;
  if (!ctx->l) {
    *valid = PETSC_FALSE;
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscCall(VecIsInvalidated(ctx->l, &inv));
  *valid = PetscNot(inv);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCScaleMultipliers_Quadratic(QPC src, QPC dst, PetscScalar scale_A, PetscScalar scale_b)
{
  QPC_Quadratic *src_ctx = (QPC_Quadratic *)src->data;
  QPC_Quadratic *dst_ctx = (QPC_Quadratic *)dst->data;
  PetscBool      inv;

  PetscFunctionBegin;
  if (src_ctx->l && dst_ctx->l) {
    PetscCall(VecIsInvalidated(src_ctx->l, &inv));
    if (inv) {
      PetscCall(VecInvalidate(dst_ctx->l));
    } else {
      PetscCall(VecCopy(src_ctx->l, dst_ctx->l));
      PetscCall(VecScale(dst_ctx->l, 1.0 / scale_A));
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCSupportFunction_Quadratic(QPC qpc, Vec v, PetscReal *val_local)
{
  QPC_Quadratic     *ctx = (QPC_Quadratic *)qpc->data;
  const PetscScalar *v_a, *r_a, *c_a = NULL;
  PetscInt           n_local, m, i, idx0, idx1;
  PetscReal          sum = 0.0, v0, v1, norm_v, r;

  PetscFunctionBegin;
  PetscCall(VecGetLocalSize(v, &n_local));
  PetscCall(VecGetLocalSize(ctx->r, &m));
  PetscCheck(n_local == 2 * m, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ, "Local size of v (%" PetscInt_FMT ") must be twice the local size of radii vector r (%" PetscInt_FMT ")", n_local, m);

  PetscCall(VecGetArrayRead(v, &v_a));
  PetscCall(VecGetArrayRead(ctx->r, &r_a));
  if (ctx->c) PetscCall(VecGetArrayRead(ctx->c, &c_a));

  for (i = 0; i < m; i++) {
    idx0   = 2 * i;
    idx1   = 2 * i + 1;
    v0     = PetscRealPart(v_a[idx0]);
    v1     = PetscRealPart(v_a[idx1]);
    norm_v = PetscSqrtReal(v0 * v0 + v1 * v1);
    r      = PetscRealPart(r_a[i]);
    if (norm_v > 0.0) {
      if (r >= PETSC_INFINITY) {
        sum = PETSC_INFINITY;
        break;
      }
      sum += r * norm_v;
      if (c_a) sum += PetscRealPart(c_a[idx0]) * v0 + PetscRealPart(c_a[idx1]) * v1;
    }
  }

  PetscCall(VecRestoreArrayRead(v, &v_a));
  PetscCall(VecRestoreArrayRead(ctx->r, &r_a));
  if (ctx->c) PetscCall(VecRestoreArrayRead(ctx->c, &c_a));
  *val_local = sum;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCDestroy_Quadratic(QPC qpc)
{
  QPC_Quadratic *ctx = (QPC_Quadratic *)qpc->data;

  PetscFunctionBegin;
  PetscCall(VecDestroy(&ctx->r));
  PetscCall(VecDestroy(&ctx->c));
  PetscCall(VecDestroy(&ctx->l));
  PetscCall(PetscObjectComposeFunction((PetscObject)qpc, "QPCQuadraticSet_Quadratic_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)qpc, "QPCQuadraticGet_Quadratic_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)qpc, "QPCQuadraticSetCenter_Quadratic_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)qpc, "QPCQuadraticGetCenter_Quadratic_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)qpc, "QPCQuadraticGetMultipliers_Quadratic_C", NULL));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PERMON_EXTERN PetscErrorCode QPCCreate_Quadratic(QPC qpc)
{
  QPC_Quadratic *ctx;

  PetscFunctionBegin;
  PetscCall(PetscNew(&ctx));
  qpc->data = (void *)ctx;

  /* set general QPC functions implemented for this QPC type */
  qpc->ops->destroy                = QPCDestroy_Quadratic;
  qpc->ops->setup                  = QPCSetUp_Quadratic;
  qpc->ops->view                   = QPCView_Quadratic;
  qpc->ops->viewkkt                = QPCViewKKT_Quadratic;
  qpc->ops->getblocksize           = QPCGetBlockSize_Quadratic;
  qpc->ops->getconstraintfunction  = QPCGetConstraintFunction_Quadratic;
  qpc->ops->getnumberofconstraints = QPCGetNumberOfConstraints_Quadratic;
  qpc->ops->project                = QPCProject_Quadratic;
  qpc->ops->islinear               = QPCIsLinear_Quadratic;
  qpc->ops->issubsymmetric         = QPCIsSubsymmetric_Quadratic;
  qpc->ops->feas                   = QPCFeas_Quadratic;
  qpc->ops->grads                  = QPCGrads_Quadratic;
  qpc->ops->gradreduced            = QPCGradReduced_Quadratic;
  qpc->ops->duplicate              = QPCDuplicate_Quadratic;
  qpc->ops->filter                 = QPCFilter_Quadratic;
  qpc->ops->shift                  = QPCShift_Quadratic;
  qpc->ops->scale                  = QPCScale_Quadratic;
  qpc->ops->addlagrangiangradient  = QPCAddLagrangianGradient_Quadratic;
  qpc->ops->computemultipliers     = QPCComputeMultipliers_Quadratic;
  qpc->ops->multipliersvalid       = QPCMultipliersValid_Quadratic;
  qpc->ops->scalemultipliers       = QPCScaleMultipliers_Quadratic;
  qpc->ops->supportfunction        = QPCSupportFunction_Quadratic;

  /* set type-specific functions */
  PetscCall(PetscObjectComposeFunction((PetscObject)qpc, "QPCQuadraticSet_Quadratic_C", QPCQuadraticSet_Quadratic));
  PetscCall(PetscObjectComposeFunction((PetscObject)qpc, "QPCQuadraticGet_Quadratic_C", QPCQuadraticGet_Quadratic));
  PetscCall(PetscObjectComposeFunction((PetscObject)qpc, "QPCQuadraticSetCenter_Quadratic_C", QPCQuadraticSetCenter_Quadratic));
  PetscCall(PetscObjectComposeFunction((PetscObject)qpc, "QPCQuadraticGetCenter_Quadratic_C", QPCQuadraticGetCenter_Quadratic));
  PetscCall(PetscObjectComposeFunction((PetscObject)qpc, "QPCQuadraticGetMultipliers_Quadratic_C", QPCQuadraticGetMultipliers_Quadratic));

  /* initialize type-specific inner data */
  ctx->r = NULL;
  ctx->c = NULL;
  ctx->l = NULL;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  QPCQuadraticSet - Sets the radii vector for quadratic (2D disk) constraints.

  Collective

  Input Parameters:
+ qpc - QPC instance
- r   - vector of non-negative radii values

  Level: intermediate

.seealso: `QPCCreateQuadratic()`, `QPCQuadraticGet()`, `QPCQuadraticGetMultipliers()`
@*/
PetscErrorCode QPCQuadraticSet(QPC qpc, Vec r)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscValidHeaderSpecific(r, VEC_CLASSID, 2);
  PetscCheckSameComm(qpc, 1, r, 2);
#if defined(PETSC_USE_DEBUG)
  {
    PetscReal min;

    PetscCall(VecMin(r, NULL, &min));
    PetscCheck(min >= 0.0, PetscObjectComm((PetscObject)qpc), PETSC_ERR_ARG_INCOMP, "r components must be non-negative");
  }
#endif
  PetscUseMethod(qpc, "QPCQuadraticSet_Quadratic_C", (QPC, Vec), (qpc, r));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  QPCQuadraticGet - Gets the radii vector of quadratic constraints.

  Not Collective

  Input Parameter:
. qpc - QPC instance

  Output Parameter:
. r - pointer to the radii vector

  Level: intermediate

.seealso: `QPCCreateQuadratic()`, `QPCQuadraticSet()`, `QPCQuadraticGetMultipliers()`
@*/
PetscErrorCode QPCQuadraticGet(QPC qpc, Vec *r)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscAssertPointer(r, 2);
  PetscUseMethod(qpc, "QPCQuadraticGet_Quadratic_C", (QPC, Vec *), (qpc, r));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  QPCQuadraticSetCenter - Sets the optional center vector for shifted quadratic (2D disk) constraints
  $(x_{2i} - c_{2i})^2 + (x_{2i+1} - c_{2i+1})^2 \le r_i^2$. Pass `NULL` to center at the origin.

  Collective

  Input Parameters:
+ qpc - QPC instance
- c   - center vector of length twice that of `r`, or `NULL` for the origin

  Level: intermediate

.seealso: `QPCCreateQuadratic()`, `QPCQuadraticGetCenter()`, `QPCQuadraticSet()`, `QPCShift()`
@*/
PetscErrorCode QPCQuadraticSetCenter(QPC qpc, Vec c)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  if (c) {
    PetscValidHeaderSpecific(c, VEC_CLASSID, 2);
    PetscCheckSameComm(qpc, 1, c, 2);
  }
  PetscUseMethod(qpc, "QPCQuadraticSetCenter_Quadratic_C", (QPC, Vec), (qpc, c));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  QPCQuadraticGetCenter - Gets the optional center vector of shifted quadratic constraints (`NULL` if centered at the origin).

  Not Collective

  Input Parameter:
. qpc - QPC instance

  Output Parameter:
. c - pointer to the center vector (may be `NULL`)

  Level: intermediate

.seealso: `QPCCreateQuadratic()`, `QPCQuadraticSetCenter()`, `QPCQuadraticGet()`
@*/
PetscErrorCode QPCQuadraticGetCenter(QPC qpc, Vec *c)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscAssertPointer(c, 2);
  PetscUseMethod(qpc, "QPCQuadraticGetCenter_Quadratic_C", (QPC, Vec *), (qpc, c));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  QPCQuadraticGetMultipliers - Gets the Lagrange multipliers vector of quadratic constraints.

  Not Collective

  Input Parameter:
. qpc - QPC instance

  Output Parameter:
. l - pointer to the Lagrange multipliers vector

  Level: intermediate

.seealso: `QPCCreateQuadratic()`, `QPCQuadraticSet()`, `QPCQuadraticGet()`
@*/
PetscErrorCode QPCQuadraticGetMultipliers(QPC qpc, Vec *l)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  PetscAssertPointer(l, 2);
  PetscUseMethod(qpc, "QPCQuadraticGetMultipliers_Quadratic_C", (QPC, Vec *), (qpc, l));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  QPCCreateQuadratic - Creates a `QPCQUADRATIC` instance representing separable 2D circular constraints
  $x_{2i}^2 + x_{2i+1}^2 \le r_i^2$.

  Collective

  Input Parameters:
+ comm - MPI communicator
. is   - index set of constrained variables, or `NULL` if all components are constrained
- r    - vector of non-negative radii values

  Output Parameter:
. qpc_out - pointer to the created QPC

  Level: intermediate

.seealso: `QPCCreate()`, `QPCQuadraticSet()`, `QPCQuadraticGet()`, `QPCQuadraticGetMultipliers()`
@*/
PetscErrorCode QPCCreateQuadratic(MPI_Comm comm, IS is, Vec r, QPC *qpc_out)
{
  QPC qpc;

  PetscFunctionBegin;
  if (is) PetscValidHeaderSpecific(is, IS_CLASSID, 2);
  PetscValidHeaderSpecific(r, VEC_CLASSID, 3);
  PetscAssertPointer(qpc_out, 4);

  PetscCall(QPCCreate(comm, &qpc));
  PetscCall(QPCSetIS(qpc, is));
  PetscCall(QPCSetType(qpc, QPCQUADRATIC));
  PetscCall(QPCQuadraticSet(qpc, r));
  *qpc_out = qpc;
  PetscFunctionReturn(PETSC_SUCCESS);
}
