import numpy as np, json, warnings; warnings.filterwarnings('ignore')
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, confusion_matrix, precision_score, recall_score, f1_score, accuracy_score
rng=np.random.default_rng(2026); n=5000
age=rng.integers(21,61,n); inc=np.round(np.exp(rng.normal(np.log(14),0.5,n)),1)
dti=np.clip(rng.normal(35,14,n),2,90).round(1); tenure=np.clip(rng.gamma(2,2.5,n),0,35).round(1)
late=rng.poisson(0.4,n); loans=rng.poisson(1.2,n); salary=(rng.random(n)<0.6).astype(int)
home=rng.choice(3,n,p=[0.45,0.30,0.25])  # 0 sở hữu,1 thuê,2 ở cùng gia đình
logit=(-3.2 + 0.09*np.maximum(dti-35,0) + 1.6*(dti>50)*(inc<12) + 1.1*np.minimum(late,3) + 0.45*np.maximum(loans-2,0)
       -0.9*np.log(inc/14) - 0.08*tenure + 0.004*(age-40)**2 - 0.6*salary + 0.5*(home==1) + rng.normal(0,0.3,n))
p=1/(1+np.exp(-logit)); y=(rng.random(n)<p).astype(int); print('default rate',y.mean())
X=np.c_[age,inc,dti,tenure,late,loans,salary,home==0,home==1,home==2].astype(float)
names=['tuổi','thu nhập','DTI','thâm niên','số lần trễ hạn','số khoản vay','nhận lương qua TK','nhà sở hữu','nhà thuê','ở cùng gia đình']
idx=rng.permutation(n); tr,va,te=idx[:3000],idx[3000:4000],idx[4000:]
sc=StandardScaler().fit(X[tr]); Z=sc.transform(X)
lr=LogisticRegression(max_iter=2000).fit(Z[tr],y[tr])
best=None
for h in [(8,),(16,8),(32,16)]:
  for a in [1e-3,1e-2,1e-1,1.0]:
    m=MLPClassifier(hidden_layer_sizes=h,activation='relu',solver='adam',alpha=a,learning_rate_init=1e-3,max_iter=300,random_state=0).fit(Z[tr],y[tr])
    auc=roc_auc_score(y[va],m.predict_proba(Z[va])[:,1]); print('val',h,a,round(auc,4))
    if best is None or auc>best[0]: best=(auc,h,a,m)
auc_v,h,a,mlp=best; print('chosen',h,a)
out={'rate':float(y.mean()),'chosen':[list(h),a]}
for nm,m in [('LR',lr),('MLP',mlp)]:
    pt=m.predict_proba(Z[te])[:,1]; auc=roc_auc_score(y[te],pt); out[nm]={'auc':auc}
    for tau in [0.5,0.3,0.2,0.15]:
        yh=(pt>=tau).astype(int); cm=confusion_matrix(y[te],yh)
        out[nm][str(tau)]=dict(acc=accuracy_score(y[te],yh),prec=precision_score(y[te],yh,zero_division=0),rec=recall_score(y[te],yh),f1=f1_score(y[te],yh),cm=cm.tolist(),flag=int(yh.sum()))
    print(nm,'AUC %.4f'%auc, {t:(round(out[nm][t]['acc'],3),round(out[nm][t]['prec'],3),round(out[nm][t]['rec'],3),out[nm][t]['cm']) for t in ['0.5','0.3','0.2','0.15']})
print('test defaults',y[te].sum(),'of',len(te))
print('nparams', sum(w.size for w in mlp.coefs_)+sum(b.size for b in mlp.intercepts_), 'n_iter',mlp.n_iter_)
out['loss_curve']=mlp.loss_curve_
out['ntest']=int(len(te)); out['ndef']=int(y[te].sum())
json.dump(out,open('app1.json','w'),default=float)
# describe feature means
print('means', dict(zip(names,np.round(X.mean(0),2))))
np.save('app1_data.npy',np.c_[X,y])
