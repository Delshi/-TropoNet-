"""Exact sum-product for four-node trees; three stored couplings per cell.

Nodes are stored in rooted topological order. parents[q,k] is the parent of
node k+1 and must be <= k. No dense coupling matrix or occupancy enumeration
is allocated by the forward. Standard differentiable PyTorch operations.
"""
import math
import torch
from torch import nn


def tree_odds(x, coupling, parents, compensation):
    """x[N,Q,4,H,W], J[Q,3], parents[Q,3], c[Q,3,2] (parent,child)."""
    field = x.new_zeros((x.shape[1], 4))
    field = field.scatter_add(1, parents, -coupling*compensation[:, :, 0])
    child = torch.arange(1, 4, device=x.device)[None].expand_as(parents)
    field = field.scatter_add(1, child, -coupling*compensation[:, :, 1])
    t = x * field[None, :, :, None, None].exp()
    incoming = [torch.ones_like(t[:, :, 0]) for _ in range(4)]
    cavity = [None]*4; message = [None]*4
    def transfer(j, r):
        return 1 + j[None, :, None, None].expm1() * (r/(1+r))
    for node in (3, 2, 1):
        cavity[node] = t[:, :, node]*incoming[node]
        message[node] = transfer(coupling[:, node-1], cavity[node])
        for parent in range(node):
            use = (parents[:, node-1] == parent)[None, :, None, None]
            incoming[parent] = incoming[parent] * torch.where(use, message[node], 1.)
    result = [t[:, :, 0]*incoming[0]]
    for node in (1, 2, 3):
        stack = torch.stack(result, 2)
        index = parents[:, node-1][None, :, None, None, None].expand(len(x), -1, 1, *x.shape[-2:])
        parent_odds = stack.gather(2, index).squeeze(2)
        down = transfer(coupling[:, node-1], parent_odds/message[node])
        result.append(cavity[node]*down)
    return torch.stack(result, 2)


def rooted_order(edges):
    """Deterministic BFS, only for construction; returns node order and parents."""
    if len(edges) != 3:
        raise ValueError('A quartet tree requires three edges')
    neighbors = [set() for _ in range(4)]
    for i,j in edges:
        if not 0 <= i < j < 4: raise ValueError('Invalid edge')
        neighbors[i].add(j); neighbors[j].add(i)
    order = [0]; parent = []
    for node in order:
        for other in sorted(neighbors[node]):
            if other not in order:
                parent.append(order.index(node)); order.append(other)
    if len(order) != 4 or len(parent) != 3: raise ValueError('Disconnected tree')
    return order, parent


class CompactReciprocalTree(nn.Module):
    """Identity-initialized learned reciprocal modulation of nonnegative hidden.

Topology/units/compensation are immutable during ordinary training. A separate
fit-only calibration may populate buffers before the first optimizer step.
"""
    def __init__(self, channels, *, seed=0, bound=math.log(4)):
        super().__init__()
        if channels % 4: raise ValueError('Need complete quartets')
        self.channels = channels; self.bound = float(bound)
        q = channels//4
        # A fixed shuffled path is the data-independent initial graph.
        gen = torch.Generator().manual_seed(seed)
        order = torch.stack([torch.randperm(4, generator=gen) for _ in range(q)])
        self.register_buffer('order', order)
        self.register_buffer('inverse', order.argsort(1))
        self.register_buffer('parents', torch.tensor([0,1,2]).repeat(q,1))
        self.register_buffer('units', torch.ones(channels))
        self.register_buffer('compensation', torch.zeros(q,3,2))
        self.theta = nn.Parameter(torch.zeros(q,3))

    def forward(self, hidden):
        unit = self.units[None,:,None,None]
        x = (hidden/unit).reshape(len(hidden), -1, 4, *hidden.shape[-2:])
        index = self.order[None,:,:,None,None].expand_as(x)
        ordered = x.gather(2,index)
        coupling = self.bound*torch.tanh(self.theta/self.bound)
        y = tree_odds(ordered,coupling,self.parents,self.compensation)
        y = y.gather(2,self.inverse[None,:,:,None,None].expand_as(y))
        delta=(y.reshape_as(hidden)-x.reshape_as(hidden))*unit
        with torch.no_grad():
            self.last_summary=torch.stack((
                delta.detach().square().mean().sqrt()/hidden.detach().square().mean().sqrt().clamp_min(1e-20),
                hidden.detach().square().mean().sqrt(),(hidden.detach()==0).float().mean()))
        return hidden+delta

    def get_extra_state(self):
        return dict(schema='M507_compact_tree_v1',channels=self.channels,bound=self.bound)

    def set_extra_state(self,state):
        if state != self.get_extra_state(): raise ValueError('Tree configuration mismatch')
