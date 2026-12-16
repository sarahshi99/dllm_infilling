"""A fixed candidate, three relative positions, and one residual log-odds."""
import torch
from torch import nn
from torch.nn import functional as F

VARIANTS = ('S_A','S_B','S_C','S_D','S_E','S_C0','S_C1')
SEEDS = (20261216,20261217,20261218)
FEATURES = ('p','ids','valid','h','comp')


def features(z, y, order, pos, tokens, mask, query, hidden, special, *, letter='E'):
    """All logits are legal T=1 X0 logits. The query is already aligned in hidden."""
    p = z.float().softmax(-1)
    col = y.view(-1,1)
    x = {'p':p.gather(1,col).flatten()}
    if letter == 'A':
        return x
    # In a continuous chain a visible token d places earlier is also d slots back.
    target = pos.gather(1,query.view(-1,1))
    distance = target-pos
    by_distance = [(mask & (distance == d)) for d in (1,2,3)]
    valid = torch.stack([v.any(1) for v in by_distance],1)
    prior = torch.stack([tokens.masked_fill(~v,0).sum(1) for v in by_distance],1)
    x.update(ids=torch.cat((col,prior),1),valid=valid.float())
    if letter in 'CE':
        idx = query.view(-1,1,1).expand(-1,1,hidden.shape[2])
        x['h'] = hidden.gather(1,idx).squeeze(1).float()
    if letter in 'DE':
        prefix = order[:,:8]
        ids = torch.where((prefix == col).cumsum(1)>0, order[:,1:9],prefix)
        mass = p.gather(1,ids)
        diff = z.gather(1,ids)-z.gather(1,col)
        # Sum the actual complement, including legal special tokens.
        specials = p.index_select(1,special).sum(1,keepdim=True)
        rest = p.scatter(1,torch.cat([col,ids],1),0.).sum(1,keepdim=True)
        x['comp'] = torch.cat((mass,diff,rest,specials),1)
    return x


def online(s, order, special, letter='E'):
    z = s['old_logits'][0]
    if letter == 'A':
        return {'p':z.float().softmax(-1)[:,s['base_candidate']]}
    return features(z,z.new_full((1,),s['base_candidate'],dtype=torch.long),
                    None if order is None else order.view(1,-1),s['position_ids'],s['token_ids'],
                    s['history_mask'][:,0],s['query_indices'][:,0],s['old_hidden'],special,letter=letter)


def log_odds(p):
    # Clamp in double to keep both endpoints finite. Compute the residual/loss in FP32.
    return torch.logit(p.double(),eps=1e-12).float()


class Scalar(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.name = name
        self.letter = name[2]
        self.identities = 0 if name.endswith('0') else 1 if name.endswith('1') else 3
        width = 1
        if self.letter != 'A':
            self.embed = nn.Linear(3584,32)
            width += 4*32+6
        if self.letter in 'CE':
            self.hidden = nn.Linear(3584,64)
            width += 64
        if self.letter in 'DE':
            width += 18
        self.mlp = nn.Sequential(nn.Linear(width,128),nn.SiLU(),nn.Linear(128,64),
                                 nn.SiLU(),nn.Linear(64,1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self,x,bank):
        p = x['p'].float()
        parts = [p[:,None]]
        if self.letter != 'A':
            valid = x['valid']
            count = 1+self.identities
            ids = x['ids'][:,:count]
            words = self.embed(F.embedding(ids,bank).float())
            history = words[:,1:]*valid[:,:count-1,None]
            prior = F.pad(history,(0,0,0,4-count)).flatten(1)
            positions = torch.stack((valid[:,0],valid[:,1]*2,valid[:,2]*3),1)
            parts.extend([words[:,0],prior,valid,positions])
        if self.letter in 'CE':
            parts.append(self.hidden(x['h']))
        if self.letter in 'DE':
            parts.append(x['comp'])
        d = self.mlp(torch.cat(parts,1)).flatten()
        return log_odds(p)+d


class Scorer:
    def __init__(self,net,bank,special):
        self.net = net.eval()
        self.bank = bank
        self.special = special
        self.graphs = {}
        self.ranked = net.letter in 'DE'

    @torch.inference_mode()
    def eager(self,state,order):
        x = online(state,order,self.special,self.net.letter)
        return float(self.net(x,self.bank).sigmoid()[0])

    def _capture(self,inputs,y):
        static = {k:v.clone() for k,v in inputs.items()}
        candidate = torch.full((1,),y,dtype=torch.long,device=self.bank.device)
        def compute():
            x = features(static['z'],candidate,static.get('order'),static.get('pos'),
                         static.get('tokens'),static.get('mask'),static.get('query'),
                         static.get('hidden'),self.special,letter=self.net.letter)
            return self.net(x,self.bank).sigmoid()[0]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                compute()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            result = compute()
        return graph,static,candidate,result

    @torch.inference_mode()
    def __call__(self,state,order):
        # Fixed shapes only. All variable inputs including y are copied on every call.
        inputs = {'z':state['old_logits'][0]}
        if self.net.letter != 'A':
            inputs.update(pos=state['position_ids'],tokens=state['token_ids'],
                          mask=state['history_mask'][:,0],query=state['query_indices'][:,0])
        if self.net.letter in 'CE':
            inputs['hidden'] = state['old_hidden']
        if self.ranked:
            inputs['order'] = order[:9].view(1,-1)
        key = state['history_mask'].numel() if self.net.letter != 'A' else 0
        y = state['base_candidate']
        if key not in self.graphs:
            self.graphs[key] = self._capture(inputs,y)
        graph,static,candidate,result = self.graphs[key]
        for k,v in inputs.items():
            static[k].copy_(v)
        candidate.fill_(y)
        graph.replay()
        return float(result)
