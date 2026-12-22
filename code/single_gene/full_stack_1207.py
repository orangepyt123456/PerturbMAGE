"""Strict nested OOF Full = calibrated response Agent + Post-only.

Y is delta log-RNA in one frozen gene order. Test rows MUST be all NaN.
Xpost and kernels contain prior/metadata features only; callers must mask graph
features out of Xpost. No test DEGs are accepted. Validation labels are not read
by this module; any outer-validation model choice belongs to the caller.
"""
import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import KFold


class StrictStack:
    def __init__(self, Xpost, Y, Ks, train_idx, panels, seed,
                 alphas=(.01, .1, 1., 10., 100., 1000.), channel_repeats=2):
        self.X = np.asarray(Xpost, float)
        self.Y = np.asarray(Y)
        self.Ks = Ks
        self.allowed = set(map(int, train_idx))
        self.panels = panels
        self.seed = int(seed)
        self.alphas = tuple(float(a) for a in alphas)
        assert self.alphas and min(self.alphas) > 0
        self.channel_repeats = int(channel_repeats)
        assert self.channel_repeats >= 1
        self.audit = []
        self.cache = {}
        assert self.X.ndim == self.Y.ndim == 2 and len(self.X) == len(self.Y)
        assert np.isfinite(self.X).all()
        for k in Ks:
            assert k.shape == (len(Y), len(Y))

    def response(self, rows, operation):
        rows = np.asarray(rows, int)
        assert set(rows) <= self.allowed, 'Response access outside outer training'
        a = self.Y[rows]
        assert np.isfinite(a).all(), 'Missing or poisoned training response'
        self.audit.append(dict(operation=operation, response_rows=rows.tolist()))
        return a

    def panel(self, i):
        assert int(i) in self.allowed
        ix = np.asarray(self.panels[int(i)], int)
        assert len(ix) and ix.min() >= 0 and ix.max() < self.Y.shape[1]
        return ix

    def folds(self, rows, salt):
        cv = KFold(n_splits=min(3, len(rows)), shuffle=True,
                   random_state=(self.seed + salt) % (2**32 - 1))
        return [(rows[a], rows[b]) for a, b in cv.split(rows)]

    def raw(self, fit, query):
        assert not set(fit) & set(query), 'OOF or held query overlaps memory'
        y = self.response(fit, 'response_memory')
        result = [np.broadcast_to(y.mean(0), (len(query), y.shape[1]))]
        for K in self.Ks:
            w = np.maximum(np.asarray(K[np.ix_(query, fit)]), 0).copy()
            assert np.isfinite(w).all()
            if len(fit) > 16:
                ix = np.argpartition(w, -16, axis=1)[:, -16:]
                keep = np.zeros_like(w, bool)
                np.put_along_axis(keep, ix, True, axis=1)
                w[~keep] = 0
            w *= w
            den = w.sum(1)
            w = np.divide(w, den[:, None], out=np.zeros_like(w), where=den[:, None] > 1e-12)
            p = w @ y
            p[den <= 1e-12] = y.mean(0)
            result.append(p)
        return np.stack(result, axis=1).astype(np.float32)

    def channel_fit(self, fit):
        key = ('agent', tuple(fit))
        if key in self.cache:
            return self.cache[key]
        oo = np.zeros((len(fit), len(self.Ks)+1, self.Y.shape[1]), np.float32)
        pos = {int(i): j for j, i in enumerate(fit)}
        for repeat in range(self.channel_repeats):
            for a, b in self.folds(fit, 1601+repeat):
                oo[[pos[int(i)] for i in b]] += self.raw(a, b)/self.channel_repeats
        y = self.response(fit, 'channel_calibration_targets')
        m = oo.shape[1]
        H = np.zeros((m, m)); f = np.zeros(m)
        for j, i in enumerate(fit):
            ix = self.panel(i); p = oo[j][:, ix].astype(float); t = y[j, ix]
            weight = 1/(len(ix)*max(float(np.mean(t*t)), 1e-12))
            H += weight*(p@p.T); f += weight*(p@t)
        H /= len(fit); f /= len(fit)
        ref = np.zeros(m); ref[0] = 1
        res = minimize(lambda w: float(w@H@w-2*f@w+1e-4*np.sum((w-ref)**2)),
            ref, jac=lambda w: 2*H@w-2*f+2e-4*(w-ref), method='SLSQP',
            bounds=[(0, 1)]*m,
            constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(m)},
            options={'maxiter':500,'ftol':1e-9})
        assert res.success, res.message
        self.cache[key] = res.x
        return res.x

    def ridge_path(self, fit, query, alphas):
        """Shared eigendecomposition across alphas; intercept/scale fit on fit only."""
        x = self.X[fit]; mu = x.mean(0); sd = x.std(0); sd[sd < 1e-8] = 1
        z = (x-mu)/sd; zm = z.mean(0); z -= zm
        y = self.response(fit, 'Post_RNA'); ym = y.mean(0); yc = y-ym
        q = (self.X[query]-mu)/sd-zm
        dual = len(fit) < z.shape[1]
        gram = z@z.T if dual else z.T@z
        ev, U = np.linalg.eigh(gram)
        ev = np.maximum(ev, 0)
        rhs = U.T@yc if dual else U.T@(z.T@yc)
        for alpha in alphas:
            projected = U@(rhs/(ev[:,None]+alpha))
            coef = z.T@projected if dual else projected
            yield q@coef+ym, dict(alpha=float(alpha), feature_mean=mu,
                feature_scale=sd, centered_feature_mean=zm, coef=coef, intercept=ym)

    def post_fit(self, fit):
        key = ('post', tuple(fit))
        if key in self.cache:
            return self.cache[key]
        scores = np.zeros(len(self.alphas)); count = 0
        for a, b in self.folds(fit, 1701):
            truth = self.response(b, 'Post_inner_CV_targets')
            for j, (p, _) in enumerate(self.ridge_path(a, b, self.alphas)):
                for k, i in enumerate(b):
                    ix = self.panel(i); y = truth[k, ix]
                    scores[j] += np.mean((p[k,ix]-y)**2)/max(np.mean(y*y), 1e-12)
            count += len(b)
        j = int(np.argmin(scores)); selected = self.alphas[j]
        _, model = next(self.ridge_path(fit, np.array([],int), [selected]))
        model['training_CV_scores'] = dict(zip(self.alphas, (scores/count).tolist()))
        self.cache[key] = model
        return model

    def components(self, fit, query):
        fit = np.asarray(fit,int); query = np.asarray(query,int)
        assert not set(fit) & set(query)
        before = len(self.audit)
        w = self.channel_fit(fit)
        post = self.post_fit(fit)
        agent = np.einsum('ncg,c->ng', self.raw(fit,query), w)
        z = (self.X[query]-post['feature_mean'])/post['feature_scale']-post['centered_feature_mean']
        predictions = np.stack([agent,z@post['coef']+post['intercept']], axis=1)
        for access in self.audit[before:]:
            assert set(access['response_rows']) <= set(fit)
            assert not set(access['response_rows']) & set(query)
        self.audit.append(dict(operation='component_fit_scope', fit_rows=fit.tolist(), query_rows=query.tolist()))
        return predictions, dict(agent_weights=w, post=post, training_rows=fit.copy())


def fit_and_predict(Xpost, Y, train_idx, val_idx, test_metadata_idx, Ks,
                    train_panels, seed=1, fusion_reg=1e-4,
                    alphas=(.01,.1,1.,10.,100.,1000.), channel_repeats=2):
    """Return delta-RNA predictions, training parameters, strict OOF and access audit.

    train_panels is a mapping {global training row index: nonself DEG indices}.
    It must contain TRAIN rows only. Validation RNA is never used in this fit.
    Outer validation may select the overall model later, before test opening.
    """
    tr = np.asarray(train_idx,int); va = np.asarray(val_idx,int); te = np.asarray(test_metadata_idx,int)
    assert len(tr)>=9 and len(set(tr))==len(tr)
    assert not(set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
    assert np.isnan(np.asarray(Y)[te]).all(), 'Test responses must be NaN sentinels, never zero-filled labels'
    assert set(map(int,train_panels)) == set(tr), 'Only training DEGs are accepted'
    assert fusion_reg >= 0
    ctx = StrictStack(Xpost,Y,Ks,tr,train_panels,seed,alphas,channel_repeats)
    oo = np.zeros((len(tr),2,np.asarray(Y).shape[1]),np.float64)
    pos = {int(i):j for j,i in enumerate(tr)}
    nested=[]
    for a,b in ctx.folds(tr,1801):
        pp,mm = ctx.components(a,b)
        oo[[pos[int(i)] for i in b]] = pp
        nested.append(dict(fit=a.tolist(),query=b.tolist(),post_alpha=mm['post']['alpha']))
    y = ctx.response(tr,'Full_stacking_targets'); A=B=0.
    for j,i in enumerate(tr):
        ix=ctx.panel(i); target=y[j,ix]; post=oo[j,1,ix]; diff=oo[j,0,ix]-post
        scale=1/(len(ix)*max(np.mean(target*target),1e-12))
        A+=scale*np.sum(diff*diff); B+=scale*np.sum(diff*(target-post))
    A/=len(tr); B/=len(tr)
    weight=float(np.clip((B+2*fusion_reg)/(A+2*fusion_reg),0,1)) if A+2*fusion_reg>0 else 1.
    pp, model=ctx.components(tr,np.r_[va,te]); ww=np.array([weight,1-weight])
    full=np.einsum('ncg,c->ng',pp,ww); nv=len(va)
    return dict(validation={'Agent-only':pp[:nv,0], 'Post-only':pp[:nv,1], 'Full':full[:nv]},
        blind={'Agent-only':pp[nv:,0], 'Post-only':pp[nv:,1], 'Full':full[nv:]},
        parameters=dict(components=model, full_weights=ww, fusion_reg=float(fusion_reg),
            expert_names=['Agent-only','Post-only'], response_memory=y.copy()),
        training_OOF=oo, nested_folds=nested, access_audit=ctx.audit,
        test_labels_accessed=False, validation_labels_used_for_fit=False)
