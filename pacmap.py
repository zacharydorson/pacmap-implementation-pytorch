import torch
from tqdm import tqdm
from random import randint, sample
from sklearn.neighbors import NearestNeighbors

# helper

def find_midpoint(X, i, num_cand):
    tmp = []
    ix = sample(range(X.shape[0]-1), num_cand)
    ix = [k if k < i else k+1 for k in ix]
    x = X[i]
    for j in ix:
        tmp.append((torch.sum((X[i] - X[j])**2), j))
    tmp = sorted(tmp, key=lambda x: x[0])
    return tmp[1]

# construction of nearest neighbors / mid pairs / far pairs 

def neighbor_sets(X, n_near = 10, n_mid_cand = 6, n_mid = 5, n_far = 20):
    device = X.device

    print("finding scaled distance nearest neighbors")
    Nn = torch.ones((X.shape[0] * n_near, 2), device=device)

    cand = min(X.shape[0], n_near+50)
    scaled_dist = torch.zeros((X.shape[0],), device=device)

    Nn_ = []

    X_cpu = X.to('cpu')

    nn_index = NearestNeighbors(n_neighbors=cand+1, metric="euclidean", algorithm="auto")
    nn_index.fit(X_cpu)
    Nn_ = nn_index.kneighbors(X_cpu, return_distance=False)
    Nn_ = torch.tensor(Nn_, device=device)

    for i, ix in tqdm(enumerate(Nn_), total=Nn_.shape[0]):
        pts = X[ix]
        dist = (pts-X[i])**2
        scaled_dist[i] = dist.sum(dim=1).mean()

    for i, y in tqdm(enumerate(Nn_), total=Nn_.shape[0]):

        s = scaled_dist[i] * scaled_dist[y[1:]]
        scaled_nn = ((X[y[1:]] - X[i])**2).sum(dim=1) / s
        _, ix = torch.sort(scaled_nn)

        t = torch.stack([(i * torch.ones(n_near, device=device)), y[1:][ix[:n_near]]], dim=1)
        
        Nn[i*10:(i+1)*10] = t

    Nn = torch.tensor(Nn.int()).to(device=device)
    
    print("finding midpoint pairs")
    Nm = []

    tmpX = X.cpu() # done on the cpu for speed
    
    for i, _ in tqdm(enumerate(tmpX), total=tmpX.shape[0]):
        for _ in range(n_mid):
            t = find_midpoint(tmpX, i, num_cand=n_mid_cand)
            Nm.append((i, t[1]))

    Nm = torch.tensor(Nm).to(device=device)

    print("finding far pairs")
    Nf = []
    
    for i, _ in tqdm(enumerate(X, start=0), total=X.shape[0]):
        blocked = set(Nn_[i].tolist())

        l = 0
        while l < n_far:
            j = randint(0, X.shape[0]-1)
            if j not in blocked:
                Nf.append((i, j))
                l += 1
            blocked.add(j)
    
    Nf = torch.tensor(Nf).to(device=device)
    
    return Nn, Nm, Nf

# parameters for scheduler and loss

wnn_1 = 2.0
wnn_2 = 3.0
wnn_3 = 1.0

wmn_max = 1000
wmn_min = 3

wfp_1 = 1.0

phase_lens = [100, 100, 250]
phase_ix = [sum(phase_lens[:i+1]) for i in range(len(phase_lens))]

def wnn(k):
    if k < phase_ix[0]:
        return wnn_1
    elif k < phase_ix[1]:
        return wnn_2
    else:
        return wnn_3

def wmn(k):
    if k < phase_ix[0]:
        a = k / phase_lens[0]
        return wmn_max * (1-a) + wmn_min * a
    elif k < phase_ix[1]:
        return wmn_min
    else:
        return 0

wfp = lambda x: wfp_1

nn_loss = lambda d: (d / (10 + d))
mn_loss = lambda d: (d / (10000 + d))
fp_loss = lambda d: 1 / (1 + d)

# step of the algorithm

def pacmap_step(emb, Nn, Nm, Nf, i, opt):
    opt.zero_grad()

    nn = (emb[Nn[:, 0].int()], emb[Nn[:, 1].int()])
    nm = (emb[Nm[:, 0]], emb[Nm[:, 1]])
    nf = (emb[Nf[:, 0]], emb[Nf[:, 1]])

    nndist = torch.sum((nn[0] - nn[1])**2, dim=1) + 1
    nmdist = torch.sum((nm[0] - nm[1])**2, dim=1) + 1
    nfdist = torch.sum((nf[0] - nf[1])**2, dim=1) + 1
    
    loss = wnn(i) * torch.mean(nn_loss(nndist)) + wmn(i) * torch.mean(mn_loss(nmdist)) + wfp(i) * torch.mean(fp_loss(nfdist))

    loss.backward()
    opt.step()

    return loss
