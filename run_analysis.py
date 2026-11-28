"""MAT 422 final project: UCI Mushroom edible vs poisonous.
Baseline, Logistic Regression, SVM (linear + RBF), with and without odor.
"""
import json, time, sys
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.inspection import permutation_importance
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif

SEED = 42
DATA = sys.argv[1]
OUT = sys.argv[2]

# PMLB copy is label-encoded in alphabetical order of the UCI full category names.
NAMES = {
 'cap-shape': ['bell','conical','convex','flat','knobbed','sunken'],
 'cap-surface': ['fibrous','grooves','scaly','smooth'],
 'cap-color': ['brown','buff','cinnamon','gray','green','pink','purple','red','white','yellow'],
 'bruises?': ['bruises','no'],
 'odor': ['almond','anise','creosote','fishy','foul','musty','none','pungent','spicy'],
 'gill-attachment': ['attached','free'],
 'gill-spacing': ['close','crowded'],
 'gill-size': ['broad','narrow'],
 'gill-color': ['black','brown','buff','chocolate','gray','green','orange','pink','purple','red','white','yellow'],
 'stalk-shape': ['enlarging','tapering'],
 'stalk-root': ['missing','bulbous','club','equal','rooted'],
 'stalk-surface-above-ring': ['fibrous','scaly','silky','smooth'],
 'stalk-surface-below-ring': ['fibrous','scaly','silky','smooth'],
 'stalk-color-above-ring': ['brown','buff','cinnamon','gray','orange','pink','red','white','yellow'],
 'stalk-color-below-ring': ['brown','buff','cinnamon','gray','orange','pink','red','white','yellow'],
 'veil-type': ['partial'],
 'veil-color': ['brown','orange','white','yellow'],
 'ring-number': ['none','one','two'],
 'ring-type': ['evanescent','flaring','large','none','pendant'],
 'spore-print-color': ['black','brown','buff','chocolate','green','orange','purple','white','yellow'],
 'population': ['abundant','clustered','numerous','scattered','several','solitary'],
 'habitat': ['grasses','leaves','meadows','paths','urban','waste','woods'],
}

if DATA.endswith('.data'):
    # Official UCI file agaricus-lepiota.data: class letter first, then 22 single-letter traits.
    LETTERS = {
     'cap-shape': 'b c x f k s', 'cap-surface': 'f g y s', 'cap-color': 'n b c g r p u e w y',
     'bruises?': 't f', 'odor': 'a l c y f m n p s', 'gill-attachment': 'a f', 'gill-spacing': 'c w',
     'gill-size': 'b n', 'gill-color': 'k n b h g r o p u e w y', 'stalk-shape': 'e t',
     'stalk-root': '? b c e r', 'stalk-surface-above-ring': 'f y k s', 'stalk-surface-below-ring': 'f y k s',
     'stalk-color-above-ring': 'n b c g o p e w y', 'stalk-color-below-ring': 'n b c g o p e w y',
     'veil-type': 'p', 'veil-color': 'n o w y', 'ring-number': 'n o t', 'ring-type': 'e f l n p',
     'spore-print-color': 'k n b h r o u w y', 'population': 'a c n s v y', 'habitat': 'g l m p u w d'}
    FULL = {  # same order as LETTERS
     'cap-shape': ['bell','conical','convex','flat','knobbed','sunken'], 'cap-surface': ['fibrous','grooves','scaly','smooth'],
     'cap-color': ['brown','buff','cinnamon','gray','green','pink','purple','red','white','yellow'],
     'bruises?': ['bruises','no'], 'odor': ['almond','anise','creosote','fishy','foul','musty','none','pungent','spicy'],
     'gill-attachment': ['attached','free'], 'gill-spacing': ['close','crowded'], 'gill-size': ['broad','narrow'],
     'gill-color': ['black','brown','buff','chocolate','gray','green','orange','pink','purple','red','white','yellow'],
     'stalk-shape': ['enlarging','tapering'], 'stalk-root': ['missing','bulbous','club','equal','rooted'],
     'stalk-surface-above-ring': ['fibrous','scaly','silky','smooth'], 'stalk-surface-below-ring': ['fibrous','scaly','silky','smooth'],
     'stalk-color-above-ring': ['brown','buff','cinnamon','gray','orange','pink','red','white','yellow'],
     'stalk-color-below-ring': ['brown','buff','cinnamon','gray','orange','pink','red','white','yellow'],
     'veil-type': ['partial'], 'veil-color': ['brown','orange','white','yellow'], 'ring-number': ['none','one','two'],
     'ring-type': ['evanescent','flaring','large','none','pendant'],
     'spore-print-color': ['black','brown','buff','chocolate','green','orange','purple','white','yellow'],
     'population': ['abundant','clustered','numerous','scattered','several','solitary'],
     'habitat': ['grasses','leaves','meadows','paths','urban','waste','woods']}
    raw = pd.read_csv(DATA, header=None, names=['class'] + list(NAMES))
    df = pd.DataFrame({c: raw[c].map(dict(zip(LETTERS[c].split(), FULL[c]))) for c in NAMES})
    y = (raw['class'] == 'p').astype(int).values
else:
    # PMLB copy (label-encoded in alphabetical order of the full category names)
    raw = pd.read_csv(DATA, sep='\t')
    df = pd.DataFrame({c: raw[c].map(dict(enumerate(NAMES[c]))) for c in NAMES})
    y = raw['target'].values  # 1 = poisonous
df = df.rename(columns={'bruises?': 'bruises'})
assert df.notna().all().all()
R = {}
R['n'] = len(df); R['n_edible'] = int((y == 0).sum()); R['n_poison'] = int((y == 1).sum())
R['n_missing_stalk_root'] = int((df['stalk-root'] == 'missing').sum())
R['levels'] = {c: int(df[c].nunique()) for c in df.columns}
df.assign(cls=np.where(y == 1, 'poisonous', 'edible')).to_csv(f'{OUT}/mushroom_decoded.csv', index=False)

# odor crosstab
ct = pd.crosstab(df['odor'], np.where(y == 1, 'poisonous', 'edible'))
R['odor_crosstab'] = ct.to_dict(orient='index')
ct2 = pd.crosstab(df['spore-print-color'], np.where(y == 1, 'poisonous', 'edible'))
R['spore_crosstab'] = ct2.to_dict(orient='index')

X = df.drop(columns=['veil-type'])  # constant column
feats = list(X.columns)
R['n_features_used'] = len(feats)

# single-feature "1R" accuracy (majority class per category), on full data, and mutual information
oner, mi = {}, {}
for c in feats:
    maj = pd.Series(y).groupby(X[c].values).agg(lambda s: int(s.mean() > 0.5))
    pred = X[c].map(maj).values
    oner[c] = float((pred == y).mean())
    p = pd.crosstab(X[c], y, normalize=True).values
    px = p.sum(1, keepdims=True); py = p.sum(0, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        mi[c] = float(np.nansum(p * np.log2(p / (px * py))))
R['one_rule_acc'] = dict(sorted(oner.items(), key=lambda kv: -kv[1]))
R['mutual_info_bits'] = dict(sorted(mi.items(), key=lambda kv: -kv[1]))
# entropy of class
pc = np.bincount(y) / len(y); R['class_entropy_bits'] = float(-(pc * np.log2(pc)).sum())

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
R['n_train'] = len(Xtr); R['n_test'] = len(Xte)
R['test_poison'] = int(yte.sum()); R['test_edible'] = int((yte == 0).sum())

def ohe():
    return OneHotEncoder(handle_unknown='ignore', sparse_output=False)

cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
MODELS = {
 'Baseline': (DummyClassifier(strategy='most_frequent'), {}),
 'Logistic Regression': (LogisticRegression(max_iter=5000, solver='lbfgs'),
                          {'clf__C': [0.001, 0.01, 0.1, 1, 10, 100]}),
 'Linear SVM': (SVC(kernel='linear'), {'clf__C': [0.001, 0.01, 0.1, 1, 10]}),
 'RBF SVM': (SVC(kernel='rbf'), {'clf__C': [0.1, 1, 10, 100], 'clf__gamma': ['scale', 0.001, 0.01, 0.1]}),
}

def metrics(yt, yp):
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(yt, yp), precision=precision_score(yt, yp, zero_division=0),
                recall=recall_score(yt, yp), f1=f1_score(yt, yp, zero_division=0),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

def run(cols, tag):
    out = {}
    fitted = {}
    for name, (est, grid) in MODELS.items():
        pipe = Pipeline([('ohe', ohe()), ('clf', est)])
        t0 = time.perf_counter()
        if grid:
            gs = GridSearchCV(pipe, grid, cv=cv, scoring='f1', n_jobs=-1, refit=True)
            gs.fit(Xtr[cols], ytr)
            best = gs.best_estimator_; bp = gs.best_params_
            cvmean = gs.best_score_; cvstd = float(gs.cv_results_['std_test_score'][gs.best_index_])
        else:
            best = pipe.fit(Xtr[cols], ytr); bp = {}
            s = cross_val_score(pipe, Xtr[cols], ytr, cv=cv, scoring='accuracy'); cvmean, cvstd = s.mean(), s.std()
        tune_time = time.perf_counter() - t0
        t0 = time.perf_counter(); best.fit(Xtr[cols], ytr); fit_time = time.perf_counter() - t0
        cva = cross_val_score(best, Xtr[cols], ytr, cv=cv, scoring='accuracy')
        yp = best.predict(Xte[cols])
        m = metrics(yte, yp)
        m.update(best_params={k.replace('clf__', ''): v for k, v in bp.items()}, cv_f1=float(cvmean), cv_f1_std=float(cvstd),
                 cv_acc=float(cva.mean()), cv_acc_std=float(cva.std()), tune_time_s=tune_time, fit_time_s=fit_time)
        if name == 'RBF SVM' or name == 'Linear SVM':
            m['n_support_vectors'] = int(best.named_steps['clf'].n_support_.sum())
        out[name] = m; fitted[name] = best
        print(tag, name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}, flush=True)
    return out, fitted

R['with_odor'], F1 = run(feats, 'WITH')
no_odor = [c for c in feats if c != 'odor']
R['without_odor'], F2 = run(no_odor, 'NO-ODOR')
no2 = [c for c in no_odor if c != 'spore-print-color']
R['without_odor_spore'], F3 = run(no2, 'NO-ODOR-SPORE')

# LR coefficients
def coefs(model):
    o = model.named_steps['ohe']; w = model.named_steps['clf'].coef_.ravel()
    names = o.get_feature_names_out()
    s = pd.Series(w, index=names).sort_values()
    return s
c1 = coefs(F1['Logistic Regression']); c2 = coefs(F2['Logistic Regression'])
R['lr_coef_with'] = {'most_poison': c1.tail(8)[::-1].round(3).to_dict(), 'most_edible': c1.head(8).round(3).to_dict(), 'n_onehot': int(len(c1))}
R['lr_coef_without'] = {'most_poison': c2.tail(8)[::-1].round(3).to_dict(), 'most_edible': c2.head(8).round(3).to_dict(), 'n_onehot': int(len(c2))}
c1.to_csv(f'{OUT}/lr_coef_with_odor.csv'); c2.to_csv(f'{OUT}/lr_coef_without_odor.csv')

# Permutation importance (whole original feature shuffled), on test set
def perm(model, cols):
    r = permutation_importance(model, Xte[cols], yte, n_repeats=20, random_state=SEED, scoring='accuracy', n_jobs=-1)
    return pd.Series(r.importances_mean, index=cols).sort_values(ascending=False), pd.Series(r.importances_std, index=cols)
for key, F, cols in [('with', F1, feats), ('without', F2, no_odor)]:
    for mname in ['Logistic Regression', 'RBF SVM']:
        m_, s_ = perm(F[mname], cols)
        R[f'perm_{key}_{mname}'] = {k: [round(float(m_[k]), 4), round(float(s_[k]), 4)] for k in m_.index[:10]}

# L1 logistic regression: how few one-hot columns are needed
l1 = {}
for C in [0.01, 0.05, 0.1, 0.5, 1]:
    p = Pipeline([('ohe', ohe()), ('clf', LogisticRegression(penalty='l1', solver='liblinear', C=C, max_iter=5000))]).fit(Xtr, ytr)
    w = p.named_steps['clf'].coef_.ravel(); nz = p.named_steps['ohe'].get_feature_names_out()[w != 0]
    l1[C] = dict(nonzero=int((w != 0).sum()), test_acc=float(accuracy_score(yte, p.predict(Xte))),
                 recall=float(recall_score(yte, p.predict(Xte))), features=list(nz) if len(nz) <= 12 else None)
R['l1_path'] = l1

# Learning curve: small training sets, repeated
sizes = [20, 50, 100, 200, 500, 1000]
lc = {m: {} for m in ['Logistic Regression', 'Linear SVM', 'RBF SVM']}
lc_no = {m: {} for m in lc}
rng = np.random.RandomState(SEED)
for n in sizes:
    for rep in range(20):
        idx = None
        # stratified subsample of training set
        sub, _, ysub, _ = train_test_split(Xtr, ytr, train_size=n, stratify=ytr, random_state=1000 + rep)
        for tag, store, cols in [('w', lc, feats), ('n', lc_no, no_odor)]:
            for mname, (est, grid) in MODELS.items():
                if mname == 'Baseline': continue
                bp = (F1 if tag == 'w' else F2)[mname].named_steps['clf'].get_params()
                clf = type(est)(**bp)
                p = Pipeline([('ohe', ohe()), ('clf', clf)]).fit(sub[cols], ysub)
                store[mname].setdefault(n, []).append(accuracy_score(yte, p.predict(Xte[cols])))
R['learning_curve'] = {m: {n: [float(np.mean(v)), float(np.std(v))] for n, v in d.items()} for m, d in lc.items()}
R['learning_curve_no_odor'] = {m: {n: [float(np.mean(v)), float(np.std(v))] for n, v in d.items()} for m, d in lc_no.items()}

# McNemar-style counts LR vs RBF SVM, no odor
for key, F, cols in [('with', F1, feats), ('without', F2, no_odor), ('without_odor_spore', F3, no2)]:
    a = F['Logistic Regression'].predict(Xte[cols]) == yte; b = F['RBF SVM'].predict(Xte[cols]) == yte
    R[f'mcnemar_{key}'] = dict(lr_right_svm_wrong=int((a & ~b).sum()), lr_wrong_svm_right=int((~a & b).sum()))

# PCA of one-hot data
Z = OneHotEncoder(sparse_output=False).fit_transform(X)
pca = PCA(2, random_state=SEED).fit(Z)
P = pca.transform(Z)
R['pca_var'] = [float(v) for v in pca.explained_variance_ratio_]
pd.DataFrame({'pc1': P[:, 0], 'pc2': P[:, 1], 'cls': y}).to_csv(f'{OUT}/pca.csv', index=False)

import sklearn, platform
R['versions'] = dict(python=platform.python_version(), sklearn=sklearn.__version__, pandas=pd.__version__, numpy=np.__version__)
json.dump(R, open(f'{OUT}/results.json', 'w'), indent=1, default=str)
print('done')
