import hashlib,itertools,math
import torch
from .sparse.compact_reciprocal_tree import rooted_order

def calibrate(model,dataset,config,device):
    """Train-only two-pass units/projection/task tree, no weight update.

    Only last hidden->logits backward. Coefficients remain zero; labels choose
    a tree, not a finite step size. Data selection is fixed before validation.
    """
    import numpy as np
    from .data import batch_for_step
    gate=model.gate;readout=model.base.stages[-1][-1].conv2
    count=config['calibration_batches']; q=gate.channels//4
    old={n:hashlib.sha256(p.detach().cpu().numpy().tobytes()).hexdigest() for n,p in model.named_parameters()}
    capture={}
    def hook(module,args):capture['h']=args[0]
    handle=readout.register_forward_pre_hook(hook)
    squares=torch.zeros(gate.channels,device=device,dtype=torch.float64); positions=0
    model.eval();ids=[]
    with torch.no_grad():
        for tick in range(count):
            x,y,ix=batch_for_step(dataset,config,tick,device);model(x)
            h=capture['h'].double();squares+=h.square().sum((0,2,3));positions+=len(h)*h.shape[2]*h.shape[3];ids.extend(ix.tolist())
        rms=(squares/positions).sqrt()
        gate.units.copy_(torch.where(rms>1e-6,rms,1.).float())
    # The zero gate is exactly identity, so units do not alter model predictions.
    num=torch.zeros(q,4,4,device=device,dtype=torch.float64);den=torch.zeros(q,4,device=device,dtype=torch.float64)
    raw=torch.zeros_like(num);diag=torch.zeros_like(den);examples=0
    for tick in range(count):
        x,y,_=batch_for_step(dataset,config,tick,device);z=model(x);h=capture['h']
        loss=torch.nn.functional.cross_entropy(z,y,reduction='sum');up=torch.autograd.grad(loss,h)[0].detach().double()
        a=(h.detach().double()/gate.units.double()[None,:,None,None]).reshape(len(h),q,4,*h.shape[-2:]);sat=a/(1+a)
        weighted=(up*h.detach().double()).reshape_as(a)
        raw+=torch.einsum('nqihw,nqjhw->qij',weighted,sat);diag+=weighted.sum((0,3,4));examples+=len(y)
        num+=torch.einsum('nqihw,nqjhw->qij',a.square(),sat);den+=a.square().sum((0,3,4))
        # Do not retain the previous full backbone graph during the next forward.
        capture.clear()
        del z,h,loss,up,a,sat,weighted
    handle.remove()
    c=torch.where(den[:,:,None]>0,num/den[:,:,None].clamp_min(1e-300),0)
    residual=(raw-c*diag[:,:,None])/examples
    pairs=list(itertools.combinations(range(4),2))
    b=torch.stack([(residual[:,i,j]+residual[:,j,i])/math.sqrt(2) for i,j in pairs],-1).cpu().numpy()
    candidates=[]
    for edges in itertools.combinations(pairs,3):
        try:order,parents=rooted_order(edges)
        except ValueError:continue
        candidates.append((edges,order,parents))
    scores=np.stack([np.square(b[:,[pairs.index(e) for e in edges]]).sum(1) for edges,_,_ in candidates],1)
    chosen=scores.argmax(1) if model.arm!='random_tree' else np.random.default_rng(config['seed']+7001).integers(len(candidates),size=q)
    orders=[];parents=[];comp=[]
    cn=c.cpu().numpy()
    for cell,index in enumerate(chosen):
        edges,order,parent=candidates[index];orders.append(order);parents.append(parent)
        comp.append([[cn[cell,order[p],order[k+1]],cn[cell,order[k+1],order[p]]] for k,p in enumerate(parent)])
    with torch.no_grad():
        gate.order.copy_(torch.tensor(orders,device=device));gate.inverse.copy_(gate.order.argsort(1))
        gate.parents.copy_(torch.tensor(parents,device=device));gate.compensation.copy_(torch.tensor(np.asarray(comp),device=device,dtype=torch.float32))
    for n,p in model.named_parameters():
        assert hashlib.sha256(p.detach().cpu().numpy().tobytes()).hexdigest()==old[n] and p.grad is None
    model.train()
    return dict(examples=examples,train_subset_indices_sha256=hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest(),
        forward_passes=2*count,hidden_backwards=count,optimizer_steps=0,trees=chosen.tolist(),
        fit_symmetric_gradient=b.tolist(),tree_scores=scores.tolist(),
        retained_squared_gradient=float(scores[np.arange(q),chosen].sum()/np.square(b).sum()) if np.square(b).sum() else None,
        units_min=float(gate.units.min()),units_max=float(gate.units.max()),old_weights_unchanged=True)
