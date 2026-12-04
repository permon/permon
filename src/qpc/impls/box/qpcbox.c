#include <../src/qpc/impls/box/qpcboximpl.h>

PetscErrorCode QPCSetUp_Box(QPC qpc)
{
  QPC_Box *ctx = (QPC_Box *)qpc->data;
  Vec      lb;

  PetscFunctionBegin;
  /* prepare lambdawork vector based on the layout of lb */
  lb = ctx->lb;
  PetscCall(VecDuplicate(lb, &qpc->lambdawork));

  // TODO: verify layout of ub somewhere in setup or in create function
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCGrads_Box(QPC qpc, Vec x, Vec g, Vec gf, Vec gc)
{
  Vec      lb, ub;
  QPC_Box *ctx = (QPC_Box *)qpc->data;

  PetscScalar *x_a, *lb_a, *ub_a, *g_a, *gf_a, *gc_a;
  PetscInt     n_local, i;

  PetscFunctionBegin;
  lb = ctx->lb;
  ub = ctx->ub;
  PetscCall(VecGetLocalSize(x, &n_local));
  PetscCall(VecGetArray(x, &x_a));
  if (lb) PetscCall(VecGetArray(lb, &lb_a));
  if (ub) PetscCall(VecGetArray(ub, &ub_a));
  PetscCall(VecGetArray(g, &g_a));
  PetscCall(VecGetArray(gf, &gf_a));
  PetscCall(VecGetArray(gc, &gc_a));

  /* TODO create free/active IS? */
  for (i = 0; i < n_local; i++) {
    if (lb && PetscAbsScalar(x_a[i] - lb_a[i]) <= qpc->astol) {
      /* active lower bound */
      gf_a[i] = 0.0;
      gc_a[i] = PetscMin(PetscRealPart(g_a[i]), 0.0);
      //} else if (ub && x_a[i] >= ub_a[i]) {
    } else if (ub && PetscAbsScalar(x_a[i] - ub_a[i]) <= qpc->astol) {
      /* active upper bound */
      gf_a[i] = 0.0;
      gc_a[i] = PetscMax(PetscRealPart(g_a[i]), 0.0);
    } else {
      /* index of this component is in FREE SET */
      gf_a[i] = g_a[i];
    }
  }

  PetscCall(VecRestoreArray(x, &x_a));
  if (lb) PetscCall(VecRestoreArray(lb, &lb_a));
  if (ub) PetscCall(VecRestoreArray(ub, &ub_a));
  PetscCall(VecRestoreArray(g, &g_a));
  PetscCall(VecRestoreArray(gf, &gf_a));
  PetscCall(VecRestoreArray(gc, &gc_a));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCGradReduced_Box(QPC qpc, Vec x, Vec gf, PetscReal alpha, Vec gr)
{
  Vec      lb, ub;
  QPC_Box *ctx = (QPC_Box *)qpc->data;

  PetscScalar *x_a, *lb_a, *ub_a, *gf_a, *gr_a;
  PetscInt     n_local, i;

  PetscFunctionBegin;
  lb = ctx->lb;
  ub = ctx->ub;
  PetscCall(VecGetLocalSize(x, &n_local));
  PetscCall(VecGetArray(x, &x_a));
  if (lb) PetscCall(VecGetArray(lb, &lb_a));
  if (ub) PetscCall(VecGetArray(ub, &ub_a));
  PetscCall(VecGetArray(gf, &gf_a));
  PetscCall(VecGetArray(gr, &gr_a));

  for (i = 0; i < n_local; i++) {
    if (lb && PetscRealPart(gf_a[i]) > 0.0) {
      gr_a[i] = PetscMin(PetscRealPart(gf_a[i]), PetscRealPart(x_a[i] - lb_a[i]) / alpha);
    } else if (ub && PetscRealPart(gf_a[i]) < 0.0) {
      gr_a[i] = PetscMax(PetscRealPart(gf_a[i]), PetscRealPart(x_a[i] - ub_a[i]) / alpha);
    }
  }

  PetscCall(VecRestoreArray(x, &x_a));
  if (lb) PetscCall(VecRestoreArray(lb, &lb_a));
  if (ub) PetscCall(VecRestoreArray(ub, &ub_a));
  PetscCall(VecRestoreArray(gf, &gf_a));
  PetscCall(VecRestoreArray(gr, &gr_a));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCFeas_Box(QPC qpc, Vec x, Vec d, PetscReal *alpha)
{
  Vec       lb, ub;
  QPC_Box  *ctx = (QPC_Box *)qpc->data;
  PetscReal alpha_temp, alpha_i;

  PetscScalar *x_a, *d_a, *lb_a, *ub_a;
  PetscInt     n_local, i;

  PetscFunctionBegin;
  lb = ctx->lb;
  ub = ctx->ub;

  alpha_temp = PETSC_INFINITY;

  PetscCall(VecGetLocalSize(x, &n_local));
  PetscCall(VecGetArray(x, &x_a));
  PetscCall(VecGetArray(d, &d_a));
  if (lb) PetscCall(VecGetArray(lb, &lb_a));
  if (ub) PetscCall(VecGetArray(ub, &ub_a));

  for (i = 0; i < n_local; i++) {
    if (PetscRealPart(d_a[i]) > 0. && lb && PetscRealPart(lb_a[i]) > PETSC_NINFINITY) {
      alpha_i = PetscRealPart(x_a[i] - lb_a[i]);
      alpha_i = alpha_i / PetscRealPart(d_a[i]);
      if (alpha_i < alpha_temp) { alpha_temp = alpha_i; }
    }

    if (PetscRealPart(d_a[i]) < 0. && ub && PetscRealPart(ub_a[i]) < PETSC_INFINITY) {
      alpha_i = PetscRealPart(x_a[i] - ub_a[i]);
      alpha_i = alpha_i / PetscRealPart(d_a[i]);

      if (alpha_i < alpha_temp) { alpha_temp = alpha_i; }
    }
  }
  *alpha = alpha_temp;

  PetscCall(VecRestoreArray(x, &x_a));
  PetscCall(VecRestoreArray(d, &d_a));
  if (lb) PetscCall(VecRestoreArray(lb, &lb_a));
  if (ub) PetscCall(VecRestoreArray(ub, &ub_a));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCBoxSet_Box(QPC qpc, Vec lb, Vec ub)
{
  QPC_Box *ctx = (QPC_Box *)qpc->data;

  PetscFunctionBegin;
  PetscCall(VecDestroy(&ctx->lb));
  PetscCall(VecDestroy(&ctx->ub));
  PetscCall(VecDestroy(&ctx->llb));
  PetscCall(VecDestroy(&ctx->lub));
  ctx->lb = lb;
  ctx->ub = ub;
  if (lb) {
    PetscCall(VecDuplicate(lb, &ctx->llb));
    PetscCall(VecInvalidate(ctx->llb));
  }
  if (ub) {
    PetscCall(VecDuplicate(ub, &ctx->lub));
    PetscCall(VecInvalidate(ctx->lub));
  }
  PetscCall(PetscObjectReference((PetscObject)lb));
  PetscCall(PetscObjectReference((PetscObject)ub));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCBoxGet_Box(QPC qpc, Vec *lb, Vec *ub)
{
  QPC_Box *ctx = (QPC_Box *)qpc->data;

  PetscFunctionBegin;
  if (lb) *lb = ctx->lb;
  if (ub) *ub = ctx->ub;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCBoxGetMultipliers_Box(QPC qpc, Vec *llb, Vec *lub)
{
  QPC_Box *ctx = (QPC_Box *)qpc->data;

  PetscFunctionBegin;
  if (llb) *llb = ctx->llb;
  if (lub) *lub = ctx->lub;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode QPCIsLinear_Box(QPC qpc, PetscBool *linear)
{
  PetscFunctionBegin;
  *linear = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode QPCIsSubsymmetric_Box(QPC qpc, PetscBool *subsymmetric)
{
  PetscFunctionBegin;
  *subsymmetric = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode QPCGetBlockSize_Box(QPC qpc, PetscInt *bs)
{
  PetscFunctionBegin;
  *bs = 1;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode QPCGetNumberOfConstraints_Box(QPC qpc, PetscInt *num)
{
  QPC_Box *ctx = (QPC_Box *)qpc->data;
  PetscInt size, bs;

  PetscFunctionBegin;
  if (qpc->is) {
    /* IS is present, return the size of IS */
    PetscCall(ISGetSize(qpc->is, &size));
    PetscCall(QPCGetBlockSize(qpc, &bs));
    *num = size / bs;
  } else {
    /* IS is not present, all components are constrained */
    PetscCall(VecGetSize(ctx->lb, &size)); /* = size of ub */
    *num = size;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode QPCGetConstraintFunction_Box(QPC qpc, Vec x_sub, Vec *hx_out)
{
  QPC_Box     *ctx = (QPC_Box *)qpc->data;
  Vec          lb, ub;
  PetscScalar *lb_a, *ub_a, *x_a, *hx_a; /* local arrays */
  PetscInt     m;                        /* local size */
  PetscInt     i;                        /* iterator */

  PetscFunctionBegin;
  lb = ctx->lb;
  ub = ctx->ub;
  PetscCall(VecGetLocalSize(qpc->lambdawork, &m));
  PetscCall(VecGetArray(x_sub, &x_a));
  PetscCall(VecGetArray(qpc->lambdawork, &hx_a));
  if (lb) PetscCall(VecGetArray(lb, &lb_a));
  if (ub) PetscCall(VecGetArray(ub, &ub_a));

  for (i = 0; i < m; i++) {
    // TODO: verify the access to arrays, with correct layout, it should be fine..
    if (lb) {
      if (ub) {
        hx_a[i] = PetscAbsScalar(x_a[i] - (ub_a[i] + lb_a[i]) / 2) - (ub_a[i] - lb_a[i]) / 2;
      } else {
        hx_a[i] = lb_a[i] - x_a[i];
      }
    } else {
      hx_a[i] = x_a[i] - ub_a[i];
    }
  }

  /* restore local arrays */
  PetscCall(VecRestoreArray(x_sub, &x_a));
  PetscCall(VecRestoreArray(qpc->lambdawork, &hx_a));
  if (lb) PetscCall(VecRestoreArray(lb, &lb_a));
  if (ub) PetscCall(VecRestoreArray(ub, &ub_a));

  *hx_out = qpc->lambdawork;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode QPCProject_Box(QPC qpc, Vec x, Vec Px)
{
  QPC_Box *ctx = (QPC_Box *)qpc->data;
  Vec      lb, ub;

  PetscFunctionBegin;
  lb = ctx->lb;
  ub = ctx->ub;
  if (lb) {
    PetscCall(VecPointwiseMax(Px, x, lb));
    if (ub) PetscCall(VecPointwiseMin(Px, Px, ub));
  } else {
    PetscCall(VecPointwiseMin(Px, x, ub));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode QPCView_Box(QPC qpc, PetscViewer viewer)
{
  QPC_Box  *ctx = (QPC_Box *)qpc->data;
  PetscBool isascii;

  PetscFunctionBegin;
  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &isascii));
  if (isascii) {
    /* print lb */
    if (ctx->lb) {
      PetscCall(PetscViewerASCIIPrintf(viewer, "lb:\n"));
      PetscCall(PetscViewerASCIIPushTab(viewer));
      PetscCall(VecView(ctx->lb, viewer));
      PetscCall(PetscViewerASCIIPopTab(viewer));
    }
    /* print ub */
    if (ctx->ub) {
      PetscCall(PetscViewerASCIIPrintf(viewer, "ub:\n"));
      PetscCall(PetscViewerASCIIPushTab(viewer));
      PetscCall(VecView(ctx->ub, viewer));
      PetscCall(PetscViewerASCIIPopTab(viewer));
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode QPCViewKKT_Box(QPC qpc, Vec x, PetscReal normb, PetscViewer viewer)
{
  QPC_Box    *ctx = (QPC_Box *)qpc->data;
  Vec         lb, ub, llb, lub, r, o;
  PetscScalar dot;
  PetscReal   norm;
  PetscBool   isascii;

  PetscFunctionBegin;
  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &isascii));
  if (isascii) {
    lb  = ctx->lb;
    ub  = ctx->ub;
    llb = ctx->llb;
    lub = ctx->lub;
    if (lb) {
      PetscCall(VecDuplicate(x, &o));
      PetscCall(VecDuplicate(x, &r));

      /* rI = norm(min(x-lb,0)) */
      PetscCall(VecSet(o, 0.0));            /* o = zeros(size(r)) */
      PetscCall(VecWAXPY(r, -1.0, lb, x));  /* r = x - lb       */
      PetscCall(VecPointwiseMin(r, r, o));  /* r = min(r,o)     */
      PetscCall(VecNorm(r, NORM_2, &norm)); /* norm = norm(r)     */
      PetscCall(PetscViewerASCIIPrintf(viewer, "r = ||min(x-lb,0)||      = %.2e    r/||b|| = %.2e\n", (double)norm, (double)norm / (double)normb));

      /* lambda >= o  =>  examine min(lambda,o) */
      PetscCall(VecSet(o, 0.0)); /* o = zeros(size(r)) */
      PetscCall(VecPointwiseMin(r, llb, o));
      PetscCall(VecNorm(r, NORM_2, &norm)); /* norm = ||min(lambda,o)|| */
      PetscCall(PetscViewerASCIIPrintf(viewer, "r = ||min(lambda_lb,0)|| = %.2e    r/||b|| = %.2e\n", (double)norm, (double)norm / (double)normb));

      /* lambda'*(lb-x) = 0 */
      PetscCall(VecCopy(lb, r));
      PetscCall(VecAXPY(r, -1.0, x));
      {
        PetscInt           i, n;
        PetscScalar       *rarr;
        const PetscScalar *larr;
        PetscCall(VecGetLocalSize(r, &n));
        PetscCall(VecGetArray(r, &rarr));
        PetscCall(VecGetArrayRead(lb, &larr));
        for (i = 0; i < n; i++)
          if (PetscRealPart(larr[i]) <= PETSC_NINFINITY) rarr[i] = -1.0;
        PetscCall(VecRestoreArray(r, &rarr));
        PetscCall(VecRestoreArrayRead(lb, &larr));
      }
      PetscCall(VecDot(llb, r, &dot));
      norm = PetscAbsScalar(dot);
      PetscCall(PetscViewerASCIIPrintf(viewer, "r = |lambda_lb'*(lb-x)|  = %.2e    r/||b|| = %.2e\n", (double)norm, (double)norm / (double)normb));

      PetscCall(VecDestroy(&o));
      PetscCall(VecDestroy(&r));
    }

    if (ub) {
      PetscCall(VecDuplicate(x, &o));
      PetscCall(VecDuplicate(x, &r));

      /* rI = norm(max(x-ub,0)) */
      PetscCall(VecDuplicate(x, &r));
      PetscCall(VecDuplicate(x, &o));
      PetscCall(VecSet(o, 0.0));            /* o = zeros(size(r)) */
      PetscCall(VecWAXPY(r, -1.0, ub, x));  /* r = x - ub       */
      PetscCall(VecPointwiseMax(r, r, o));  /* r = max(r,o)     */
      PetscCall(VecNorm(r, NORM_2, &norm)); /* norm = norm(r)     */
      PetscCall(PetscViewerASCIIPrintf(viewer, "r = ||max(x-ub,0)||      = %.2e    r/||b|| = %.2e\n", (double)norm, (double)norm / (double)normb));

      /* lambda >= o  =>  examine min(lambda,o) */
      PetscCall(VecSet(o, 0.0)); /* o = zeros(size(r)) */
      PetscCall(VecPointwiseMin(r, lub, o));
      PetscCall(VecNorm(r, NORM_2, &norm)); /* norm = ||min(lambda,o)|| */
      PetscCall(PetscViewerASCIIPrintf(viewer, "r = ||min(lambda_ub,0)|| = %.2e    r/||b|| = %.2e\n", (double)norm, (double)norm / (double)normb));

      /* lambda'*(x-ub) = 0 */
      PetscCall(VecCopy(ub, r));
      PetscCall(VecAYPX(r, -1.0, x));
      {
        PetscInt           i, n;
        PetscScalar       *rarr;
        const PetscScalar *uarr;
        PetscCall(VecGetLocalSize(r, &n));
        PetscCall(VecGetArray(r, &rarr));
        PetscCall(VecGetArrayRead(ub, &uarr));
        for (i = 0; i < n; i++)
          if (PetscRealPart(uarr[i]) >= PETSC_INFINITY) rarr[i] = 1.0;
        PetscCall(VecRestoreArray(r, &rarr));
        PetscCall(VecRestoreArrayRead(ub, &uarr));
      }
      PetscCall(VecDot(lub, r, &dot));
      norm = PetscAbsScalar(dot);
      PetscCall(PetscViewerASCIIPrintf(viewer, "r = |lambda_ub'*(x-ub)|  = %.2e    r/||b|| = %.2e\n", (double)norm, (double)norm / (double)normb));

      PetscCall(VecDestroy(&o));
      PetscCall(VecDestroy(&r));
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCDuplicate_Box(QPC qpc, QPC *newqpc)
{
  QPC_Box *ctx   = (QPC_Box *)qpc->data;
  Vec      lbnew = NULL, ubnew = NULL;

  PetscFunctionBegin;
  if (ctx->lb) {
    PetscCall(VecDuplicate(ctx->lb, &lbnew));
    PetscCall(VecCopy(ctx->lb, lbnew));
  }
  if (ctx->ub) {
    PetscCall(VecDuplicate(ctx->ub, &ubnew));
    PetscCall(VecCopy(ctx->ub, ubnew));
  }
  PetscCall(QPCCreateBox(PetscObjectComm((PetscObject)qpc), qpc->is, lbnew, ubnew, newqpc));
  PetscCall(VecDestroy(&lbnew));
  PetscCall(VecDestroy(&ubnew));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCFilter_Box(QPC qpc, PetscReal tol)
{
  QPC_Box *ctx = (QPC_Box *)qpc->data;

  PetscFunctionBegin;
  if (ctx->lb) PetscCall(VecFilter(ctx->lb, tol));
  if (ctx->ub) PetscCall(VecFilter(ctx->ub, tol));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCShift_Box(QPC qpc, Vec shift)
{
  QPC_Box *ctx = (QPC_Box *)qpc->data;

  PetscFunctionBegin;
  if (ctx->lb) PetscCall(VecAXPY(ctx->lb, -1.0, shift));
  if (ctx->ub) PetscCall(VecAXPY(ctx->ub, -1.0, shift));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCScale_Box(QPC qpc, PetscScalar scale)
{
  QPC_Box *ctx = (QPC_Box *)qpc->data;

  PetscFunctionBegin;
  PetscCheck(PetscRealPart(scale) > 0.0, PetscObjectComm((PetscObject)qpc), PETSC_ERR_ARG_OUTOFRANGE, "Scale factor must be positive, got %g", (double)PetscRealPart(scale));
  if (ctx->lb) PetscCall(VecScaleSkipInf(ctx->lb, scale));
  if (ctx->ub) PetscCall(VecScaleSkipInf(ctx->ub, scale));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCAddLagrangianGradient_Box(QPC qpc, Vec x, Vec r, char kkt_name[], size_t kkt_name_len, PetscBool *avail)
{
  QPC_Box  *ctx    = (QPC_Box *)qpc->data;
  PetscBool inv_lb = PETSC_FALSE, inv_ub = PETSC_FALSE;

  PetscFunctionBegin;
  if (ctx->lb) {
    PetscCall(VecIsInvalidated(ctx->llb, &inv_lb));
    if (kkt_name) PetscCall(PetscStrlcat(kkt_name, " - lambda_lb", kkt_name_len));
  }
  if (ctx->ub) {
    PetscCall(VecIsInvalidated(ctx->lub, &inv_ub));
    if (kkt_name) PetscCall(PetscStrlcat(kkt_name, " + lambda_ub", kkt_name_len));
  }
  if (inv_lb || inv_ub) {
    *avail = PETSC_FALSE;
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  if (ctx->lb) PetscCall(VecAXPY(r, -1.0, ctx->llb));
  if (ctx->ub) PetscCall(VecAXPY(r, 1.0, ctx->lub));
  *avail = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCComputeMultipliers_Box(QPC qpc, Vec x, Vec g)
{
  QPC_Box *ctx = (QPC_Box *)qpc->data;

  PetscFunctionBegin;
  if (ctx->lb) PetscCall(VecCopy(g, ctx->llb));
  if (ctx->ub) {
    PetscCall(VecCopy(g, ctx->lub));
    PetscCall(VecScale(ctx->lub, -1.0));
  }
  if (ctx->lb && ctx->ub) {
    Vec zero;

    PetscCall(VecDuplicate(ctx->llb, &zero));
    PetscCall(VecZeroEntries(zero));
    PetscCall(VecPointwiseMax(ctx->llb, ctx->llb, zero));
    PetscCall(VecPointwiseMax(ctx->lub, ctx->lub, zero));
    PetscCall(VecDestroy(&zero));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCMultipliersValid_Box(QPC qpc, PetscBool *valid)
{
  QPC_Box  *ctx    = (QPC_Box *)qpc->data;
  PetscBool inv_lb = PETSC_FALSE, inv_ub = PETSC_FALSE;

  PetscFunctionBegin;
  if (ctx->lb) PetscCall(VecIsInvalidated(ctx->llb, &inv_lb));
  if (ctx->ub) PetscCall(VecIsInvalidated(ctx->lub, &inv_ub));
  *valid = (PetscBool)(!inv_lb && !inv_ub);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCScaleMultipliers_Box(QPC src, QPC dst, PetscScalar scale_A, PetscScalar scale_b)
{
  QPC_Box  *src_ctx = (QPC_Box *)src->data;
  QPC_Box  *dst_ctx = (QPC_Box *)dst->data;
  PetscBool inv;

  PetscFunctionBegin;
  if (src_ctx->lb && dst_ctx->lb) {
    PetscCall(VecIsInvalidated(src_ctx->llb, &inv));
    if (inv) {
      PetscCall(VecInvalidate(dst_ctx->llb));
    } else {
      PetscCall(VecCopy(src_ctx->llb, dst_ctx->llb));
      PetscCall(VecScale(dst_ctx->llb, 1.0 / scale_b));
    }
  }
  if (src_ctx->ub && dst_ctx->ub) {
    PetscCall(VecIsInvalidated(src_ctx->lub, &inv));
    if (inv) {
      PetscCall(VecInvalidate(dst_ctx->lub));
    } else {
      PetscCall(VecCopy(src_ctx->lub, dst_ctx->lub));
      PetscCall(VecScale(dst_ctx->lub, 1.0 / scale_b));
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode QPCSupportFunction_Box(QPC qpc, Vec v, PetscReal *val_local)
{
  QPC_Box           *ctx = (QPC_Box *)qpc->data;
  const PetscScalar *v_a, *lb_a = NULL, *ub_a = NULL;
  PetscInt           n_local, i;
  PetscReal          sum = 0.0, vi, bi;

  PetscFunctionBegin;
  PetscCall(VecGetLocalSize(v, &n_local));
  PetscCall(VecGetArrayRead(v, &v_a));
  if (ctx->lb) PetscCall(VecGetArrayRead(ctx->lb, &lb_a));
  if (ctx->ub) PetscCall(VecGetArrayRead(ctx->ub, &ub_a));

  for (i = 0; i < n_local; i++) {
    vi = PetscRealPart(v_a[i]);
    if (vi > 0.0) {
      if (!ub_a || PetscRealPart(ub_a[i]) >= PETSC_INFINITY) {
        sum = PETSC_INFINITY;
        break;
      }
      bi = PetscRealPart(ub_a[i]);
      sum += vi * bi;
    } else if (vi < 0.0) {
      if (!lb_a || PetscRealPart(lb_a[i]) <= PETSC_NINFINITY) {
        sum = PETSC_INFINITY;
        break;
      }
      bi = PetscRealPart(lb_a[i]);
      sum += vi * bi;
    }
  }

  PetscCall(VecRestoreArrayRead(v, &v_a));
  if (ctx->lb) PetscCall(VecRestoreArrayRead(ctx->lb, &lb_a));
  if (ctx->ub) PetscCall(VecRestoreArrayRead(ctx->ub, &ub_a));
  *val_local = sum;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode QPCDestroy_Box(QPC qpc)
{
  QPC_Box *ctx = (QPC_Box *)qpc->data;

  PetscFunctionBegin;
  if (ctx->lb) {
    PetscCall(VecDestroy(&ctx->lb));
    PetscCall(VecDestroy(&ctx->llb));
  }
  if (ctx->ub) {
    PetscCall(VecDestroy(&ctx->ub));
    PetscCall(VecDestroy(&ctx->lub));
  }
  PetscCall(PetscObjectComposeFunction((PetscObject)qpc, "QPCBoxSet_Box_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)qpc, "QPCBoxGet_Box_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)qpc, "QPCBoxGetMultipliers_Box_C", NULL));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PERMON_EXTERN PetscErrorCode QPCCreate_Box(QPC qpc)
{
  QPC_Box *ctx;

  PetscFunctionBegin;
  PetscCall(PetscNew(&ctx));
  qpc->data = (void *)ctx;

  /* set general QPC functions already implemented for this QPC type */
  qpc->ops->destroy                = QPCDestroy_Box;
  qpc->ops->setup                  = QPCSetUp_Box;
  qpc->ops->view                   = QPCView_Box;
  qpc->ops->viewkkt                = QPCViewKKT_Box;
  qpc->ops->getblocksize           = QPCGetBlockSize_Box;
  qpc->ops->getconstraintfunction  = QPCGetConstraintFunction_Box;
  qpc->ops->getnumberofconstraints = QPCGetNumberOfConstraints_Box;
  qpc->ops->project                = QPCProject_Box;
  qpc->ops->islinear               = QPCIsLinear_Box;
  qpc->ops->issubsymmetric         = QPCIsSubsymmetric_Box;
  qpc->ops->feas                   = QPCFeas_Box;
  qpc->ops->grads                  = QPCGrads_Box;
  qpc->ops->gradreduced            = QPCGradReduced_Box;
  qpc->ops->duplicate              = QPCDuplicate_Box;
  qpc->ops->filter                 = QPCFilter_Box;
  qpc->ops->shift                  = QPCShift_Box;
  qpc->ops->scale                  = QPCScale_Box;
  qpc->ops->addlagrangiangradient  = QPCAddLagrangianGradient_Box;
  qpc->ops->computemultipliers     = QPCComputeMultipliers_Box;
  qpc->ops->multipliersvalid       = QPCMultipliersValid_Box;
  qpc->ops->scalemultipliers       = QPCScaleMultipliers_Box;
  qpc->ops->supportfunction        = QPCSupportFunction_Box;

  /* set type-specific functions */
  PetscCall(PetscObjectComposeFunction((PetscObject)qpc, "QPCBoxSet_Box_C", QPCBoxSet_Box));
  PetscCall(PetscObjectComposeFunction((PetscObject)qpc, "QPCBoxGet_Box_C", QPCBoxGet_Box));
  PetscCall(PetscObjectComposeFunction((PetscObject)qpc, "QPCBoxGetMultipliers_Box_C", QPCBoxGetMultipliers_Box));

  /* initialize type-specific inner data */
  ctx->lb  = NULL;
  ctx->ub  = NULL;
  ctx->llb = NULL;
  ctx->lub = NULL;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode QPCBoxSet(QPC qpc, Vec lb, Vec ub)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  if (lb) PetscValidHeaderSpecific(lb, VEC_CLASSID, 2);
  if (ub) PetscValidHeaderSpecific(ub, VEC_CLASSID, 3);
  PetscCheck(lb || ub, PetscObjectComm((PetscObject)qpc), PETSC_ERR_ARG_NULL, "lb and ub cannot be both NULL");
#if defined(PETSC_USE_DEBUG)
  if (lb && ub) {
    Vec       diff;
    PetscReal min;

    PetscCall(VecDuplicate(lb, &diff));
    PetscCall(VecWAXPY(diff, -1.0, lb, ub));
    PetscCall(VecMin(diff, NULL, &min));
    /* TODO verify that algorithms work with min = 0 */
    PetscCheck(min >= 0.0, PetscObjectComm((PetscObject)qpc), PETSC_ERR_ARG_INCOMP, "lb components must be smaller than ub components");
    PetscCall(VecDestroy(&diff));
  }
#endif

  PetscUseMethod(qpc, "QPCBoxSet_Box_C", (QPC, Vec, Vec), (qpc, lb, ub));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode QPCBoxGet(QPC qpc, Vec *lb, Vec *ub)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  if (lb) PetscAssertPointer(lb, 2);
  if (ub) PetscAssertPointer(ub, 3);

  PetscUseMethod(qpc, "QPCBoxGet_Box_C", (QPC, Vec *, Vec *), (qpc, lb, ub));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode QPCBoxGetMultipliers(QPC qpc, Vec *llb, Vec *lub)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(qpc, QPC_CLASSID, 1);
  if (llb) PetscAssertPointer(llb, 2);
  if (lub) PetscAssertPointer(lub, 3);

  PetscUseMethod(qpc, "QPCBoxGetMultipliers_Box_C", (QPC, Vec *, Vec *), (qpc, llb, lub));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
QPCCreateBox - create QPC Box instance; set the type of QPC to Box, set vector of variables, set index set of constrained components, set the value of lower and upper bounds

Parameters:
+ comm - MPI comm
. x - vector of variables
. is - index set of constrained variables, if NULL then all compoments are constrained
. lb - the vector with lower bounds values
. ub - the vector with upper bounds values
- qpc_out - pointer to QPC

Level: intermediate
@*/
PetscErrorCode QPCCreateBox(MPI_Comm comm, IS is, Vec lb, Vec ub, QPC *qpc_out)
{
  QPC qpc;

  PetscFunctionBegin;
  /* verify input data */
  if (is) PetscValidHeaderSpecific(is, IS_CLASSID, 2);
  if (lb) PetscValidHeaderSpecific(lb, VEC_CLASSID, 3);
  if (ub) PetscValidHeaderSpecific(ub, VEC_CLASSID, 4);
  PetscAssertPointer(qpc_out, 5);

  PetscCall(QPCCreate(comm, &qpc));
  PetscCall(QPCSetIS(qpc, is));
  PetscCall(QPCSetType(qpc, QPCBOX));
  PetscCall(QPCBoxSet(qpc, lb, ub));
  *qpc_out = qpc;
  PetscFunctionReturn(PETSC_SUCCESS);
}
