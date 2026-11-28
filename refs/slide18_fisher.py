import numpy as np

def fisher_score(x, y):
    """Tiêu chí Fisher cho MỘT đặc trưng, bài toán 2 lớp (y ∈ {0, 1})."""
    x1, x0 = x[y == 1], x[y == 0]
    return (x1.mean() - x0.mean()) ** 2 / (x1.var() + x0.var())

def corr_matrix(X):
    """Ma trận tương quan Pearson giữa các cột của X (n × d)."""
    Z = (X - X.mean(axis=0)) / X.std(axis=0)
    return Z.T @ Z / len(X)

dti  = np.array([50, 60, 55, 55, 30, 40, 35, 35])
tuoi = np.array([25, 55, 40, 40, 30, 50, 40, 40])
y    = np.array([ 1,  1,  1,  1,  0,  0,  0,  0])     # 1 = vỡ nợ
print(fisher_score(dti, y), fisher_score(tuoi, y))     # 16.0  0.0
