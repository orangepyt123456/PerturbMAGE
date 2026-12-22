"""Small synthetic audit; no real held responses are opened."""
import json
import numpy as np
from sklearn.linear_model import Ridge
from full_stack_1207 import StrictStack,fit_and_predict

rng=np.random.default_rng(1207);n=24;g=9
X=rng.normal(size=(n,7));Y=rng.normal(size=(n,g));tr=np.arange(18);va=np.arange(18,21);te=np.arange(21,24);Y[te]=np.nan
E=rng.normal(size=(n,5));K=np.maximum(E@E.T,0);np.fill_diagonal(K,0)
panels={int(i):np.arange(g) for i in tr}
ridge_ctx=StrictStack(X,Y,[K],tr,panels,5,alphas=(1.,100.),channel_repeats=1)
for p,m in ridge_ctx.ridge_path(tr,va,[1.,100.]):
 reference=Ridge(alpha=m['alpha']).fit((X[tr]-m['feature_mean'])/m['feature_scale'],Y[tr])
 expected=reference.predict((X[va]-m['feature_mean'])/m['feature_scale'])
 np.testing.assert_allclose(p,expected,rtol=1e-7,atol=1e-8)
def run(y):return fit_and_predict(X,y,tr,va,te,[K],panels,seed=5,alphas=(1.,100.),channel_repeats=1)
a=run(Y);mutated=Y.copy();mutated[va]=54321.;b=run(mutated)
for label in a['blind']:
 np.testing.assert_allclose(a['blind'][label],b['blind'][label],rtol=0,atol=0)
np.testing.assert_array_equal(a['parameters']['full_weights'],b['parameters']['full_weights'])
np.testing.assert_array_equal(a['parameters']['components']['agent_weights'],b['parameters']['components']['agent_weights'])
np.testing.assert_array_equal(a['parameters']['components']['post']['coef'],b['parameters']['components']['post']['coef'])
# Query response cannot influence either component's fit, including alpha choice.
fit=tr[1:];query=tr[:1];ca=StrictStack(X,Y,[K],tr,panels,5,alphas=(1.,100.),channel_repeats=1);pa,ma=ca.components(fit,query)
poison=Y.copy();poison[query]=1e6;cb=StrictStack(X,poison,[K],tr,panels,5,alphas=(1.,100.),channel_repeats=1);pb,mb=cb.components(fit,query)
np.testing.assert_allclose(pa,pb,rtol=0,atol=0);assert ma['post']['alpha']==mb['post']['alpha']
for ctx in [ca,cb]:
 for item in ctx.audit:
  if 'response_rows' in item:assert not set(item['response_rows'])&set(query)
# Finite held responses are actively rejected, rather than accepted as targets.
for replacement in [0.,12345.]:
 poison=Y.copy();poison[te]=replacement
 try:run(poison)
 except AssertionError as exc:assert 'NaN sentinels' in str(exc)
 else:raise AssertionError('Finite held-test responses were accepted')
# Different NaN payloads remain inert and preserve all blind predictions.
negative_nan=Y.copy();negative_nan[te]=-np.nan;c=run(negative_nan)
for label in a['blind']:np.testing.assert_array_equal(a['blind'][label],c['blind'][label])
for access in a['access_audit']:
 if 'response_rows' in access:assert set(access['response_rows'])<=set(tr)
print(json.dumps(dict(status='passed',validation_RNA_mutation_preserves_fits_and_blind_predictions=True,
 inner_query_RNA_mutation_preserves_component_fit_and_alpha=True,
 finite_test_RNA_rejected_including_zero_fill=True,NaN_payload_does_not_change_predictions=True,
 all_recorded_response_accesses_within_training=True,ridge_path_matches_sklearn=True,
 full_experts=['Agent-only','Post-only']),indent=2))
