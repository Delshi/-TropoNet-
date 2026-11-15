"""Sparse ResNet18 and identity-initialized compartment/cooperation operators."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .sparse.packed_model import PackedModel, load_v027_reference
from .sparse.packed_layers import PackedConv2d, PackedLinear, _layout, _core, _PackedConvFunction
from .sparse.packed_optimizer import PackedModelAdam
from .sparse.packed_srigl import PackedSRigLAdapter
from .sparse.compact_reciprocal_tree import CompactReciprocalTree


class Compartment(nn.Module):
    """Balanced disjoint input branches, sharing the original active weights.

    Compute the original convolution once and a half-support convolution once.
    The second branch is their difference. This deliberately preserves the exact
    original reduction at zero amplitude, at the price of additional arithmetic.
    No extra connectivity or independent copy of a convolution weight is learned.
    """
    def __init__(self, layer, seed):
        super().__init__()
        if not isinstance(layer, PackedConv2d):
            raise ValueError('Compartment conv1 must have partial packed support')
        generator = torch.Generator().manual_seed(seed)
        ids, counts = [], []
        crow = layer.crow_indices.cpu().tolist()
        for start, end in zip(crow[:-1], crow[1:]):
            chosen = torch.randperm(end-start, generator=generator)[:(end-start)//2].sort().values+start
            ids.append(chosen); counts.append(len(chosen))
        selected = torch.cat(ids)
        self.register_buffer('selected', selected)
        self.register_buffer('crow', torch.tensor([0]+counts).cumsum(0))
        self.register_buffer('col', layer.col_indices[selected].clone())
        self.amplitude = nn.Parameter(torch.zeros(layer.out_channels))
        self.thresholds = nn.Parameter(torch.zeros(2, layer.out_channels))
        self._cached = None
        self._telemetry = _core.SparseLayoutCache(max_entries=1)

    def forward(self, x, z, normalized, layer, bn):
        values = layer.values.index_select(0, self.selected)
        stamp = (values.device, values.dtype, self.crow._version, self.col._version)
        if self._cached is None or self._cached[0] != stamp:
            self._cached = (stamp, _layout(self.crow, self.col, values,
                            layer.out_channels, math.prod(layer.weight_shape[1:])))
        z1 = _PackedConvFunction.apply(x, values, None, self._cached[1], layer.kernel_size,
                layer.stride, layer.padding, layer.dilation, layer.workspace_bytes,
                self._telemetry, layer.backend)
        if bn.training:
            mean = z.mean((0, 2, 3)); variance = z.var((0, 2, 3), unbiased=False)
        else:
            mean, variance = bn.running_mean, bn.running_var
        shape = (1, -1, 1, 1)
        s1 = (z1-.5*mean.reshape(shape)) * (bn.weight / (variance+bn.eps).sqrt()).reshape(shape)
        s1 = s1 + .5*bn.bias.reshape(shape)
        s2 = normalized-s1
        ordinary = F.relu(normalized)
        difference = F.relu(s1-self.thresholds[0].reshape(shape)) + F.relu(s2-self.thresholds[1].reshape(shape))-ordinary
        return F.relu(ordinary + self.amplitude.tanh().reshape(shape)*difference)


class RestoredNet(nn.Module):
    def __init__(self, base, arm, seed):
        super().__init__()
        self.base, self.arm = base, arm
        self.compartments = nn.ModuleList()
        if arm in ('compartment', 'full'):
            self.compartments.extend(Compartment(b.conv1, seed+900+i)
                                     for i,b in enumerate(base.blocks().values()))
        channels = base.stages[-1][-1].conv2.in_channels
        self.gate = CompactReciprocalTree(channels, seed=seed) if arm in ('cooperation','random_tree','full') else nn.Identity()

    def forward(self, x):
        x = self.base.stem(x)
        blocks = list(self.base.blocks().values())
        for i,b in enumerate(blocks):
            z = b.conv1(x); s = b.bn1(z)
            h = self.compartments[i](x,z,s,b.conv1,b.bn1) if self.compartments else F.relu(s)
            if i == len(blocks)-1:
                h = self.gate(h)
            x = F.relu(b.bn2(b.conv2(h))+b.shortcut(x))
        return self.base.linear(F.avg_pool2d(x,x.shape[-2:]).flatten(1))

    def restore(self, state, device):
        # SRigL may change CSR lengths. Reconstruct before binding the optimizer.
        base_state = {k[5:]:v for k,v in state.items() if k.startswith('base.')}
        self.base = PackedModel.from_state_dict(base_state, device=device)
        self.load_state_dict(state)


def build(config, arm):
    from .config import ARMS
    if arm not in ARMS: raise ValueError(arm)
    reference, _ = load_v027_reference()
    dense = reference.Model(widths=tuple(config['widths']), seed=config['seed'],
        density=float(config['density']), initialization='legacy_v022', execution_backend='dense_reference')
    base = PackedModel.from_dense(dense, backend='cusparse_alg3', workspace_bytes=32<<20)
    del dense
    return RestoredNet(base, arm, config['seed'])


def optimizer(model, config):
    return PackedModelAdam(model, lr=config['lr'], betas=tuple(config['betas']), eps=config['eps'],
                           chi_enabled=False, v_min=1e-12, rho_v=1., weight_decay=config['weight_decay'])


def scheduler(model, opt, config, total_steps, arm, *, initialize=True):
    if arm != 'srigl': return None
    result = PackedSRigLAdapter(model,opt,total_steps,seed=config['seed'],density=float(config['density']),
                               initialize=initialize,no_ablation_module_names=('base.linear',))
    result.delta=config['srigl_delta']; result.alpha=config['srigl_alpha']
    result.gamma_sal=config['srigl_gamma_sal']; result.T_end=int(total_steps*config['srigl_end_fraction'])
    return result


def inventory(model, topology=None):
    layers = {}
    for name,m in model.named_modules():
        if isinstance(m,(PackedConv2d,PackedLinear)):
            layers[name]=dict(ambient=math.prod(m.weight_shape),active=m.values.numel(),backend=m.backend)
        elif isinstance(m,(nn.Conv2d,nn.Linear)):
            layers[name]=dict(ambient=m.weight.numel(),active=m.weight.numel(),backend='dense ERK exception')
    return dict(backend='CSR active-only weights and arithmetic; explicit ERK dense exceptions',layers=layers,
                active_weight_slots=sum(v['active'] for v in layers.values()),
                ambient_weight_slots=sum(v['ambient'] for v in layers.values()),
                trainable_parameters=sum(p.numel() for p in model.parameters()),
                parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
                buffer_bytes=sum(p.numel()*p.element_size() for p in model.buffers()))


def diagnostics(model, topology=None):
    result = {}
    for name,m in model.named_modules():
        if isinstance(m,CompactReciprocalTree):
            j=m.bound*torch.tanh(m.theta.detach()/m.bound)
            result[name+'/coupling_norm']=float(j.norm())
            result[name+'/coupling_max']=float(j.abs().max())
            result[name+'/positive_fraction']=float((j>0).float().mean())
            result[name+'/saturation_fraction']=float((m.theta.detach().abs()>2*m.bound).float().mean())
            if m.theta.grad is not None: result[name+'/theta_gradient_norm']=float(m.theta.grad.detach().norm())
            if hasattr(m,'last_summary'):
                for key,value in zip(('hidden_pre_update_relative_change','hidden_pre_update_rms','hidden_pre_update_zero_fraction'),m.last_summary.cpu().tolist()):
                    result[name+'/'+key]=value
    for i,m in enumerate(model.compartments):
        result[f'compartments.{i}/amplitude_rms']=float(m.amplitude.detach().tanh().square().mean().sqrt())
        result[f'compartments.{i}/threshold_rms']=float(m.thresholds.detach().square().mean().sqrt())
    if topology is not None:
        result['srigl/rewires']=topology.rigl_steps
    return result


def calibrate(model, dataset, config, device):
    from .calibration import calibrate as fit
    return fit(model,dataset,config,device)
