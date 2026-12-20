"""Signed amplitude loaders, coherent SelectSwap and a small explicit OpenQASM 2 circuit."""
import math
import numpy as np

def levels(n):
    if n<1 or (n & (n-1)):raise ValueError('size must be a power of two')
    return n.bit_length()-1

def tree(x):
    """Angles theta for Ry(2 theta). The last level carries both signs."""
    x=np.atleast_2d(np.asarray(x,dtype=float))
    n,d=x.shape
    h=levels(d)
    if h==0:raise ValueError('dimension at least two')
    out=[]
    for j in range(h):
        if j==h-1: a,b=x[:,::2],x[:,1::2]
        else:
            norms=np.linalg.norm(x.reshape(n,2**(j+1),-1),axis=-1)
            a,b=norms[:,::2],norms[:,1::2]
        out.append(np.arctan2(b,a))
    return out

def code(x,b):
    if b<1 or b>48:raise ValueError('angle precision 1..48 bits for the float reference')
    return np.rint(np.asarray(x)*(2**b/(2*np.pi))).astype(np.int64)%(1<<b)

def decode(v,b):return v*(2*np.pi/(1<<b))

def amplitudes(ts):
    a=np.ones((len(ts[0]),1))
    for angles in ts:
        a=np.stack([a*np.cos(angles),a*np.sin(angles)],axis=2).reshape(len(a),-1)
    return a

def block_parameters(q,k,c,b):
    q=np.asarray(q,float)
    x=np.asarray(k,float)-c
    lengths=np.linalg.norm(x,axis=1)
    M=lengths.max()
    if np.linalg.norm(q)==0 or M==0:raise ValueError('zero signal, use uniform bypass')
    phi=np.arccos(np.clip(lengths/M,0.,1.))
    return code(phi,b),[code(x,b) for x in tree(x)], [code(x,b) for x in tree(q)],M

def rounded_diagonal(q,k,c,b):
    k=np.asarray(k,float);q=np.asarray(q,float)
    if not np.linalg.norm(q) or np.all(k==c):return np.zeros(len(k)),0.
    flag,kt,qt,M=block_parameters(q,k,c,b)
    kd=amplitudes([decode(t,b) for t in kt])
    qd=amplitudes([decode(t,b) for t in qt])[0]
    return np.cos(decode(flag,b))*np.einsum('ij,j->i',kd,qd),M

def select_plan(L,b,cap=None):
    """All power-of-two swap widths, including no swap, with a clean reversible read and inverse."""
    a=levels(L)
    best=None
    for s in range(a+1):
        lam=1<<s
        groups=L//lam
        work=b*lam+max(0,a-s-1)
        if cap is not None and work>cap:continue
        cost=4*max(0,groups-2)+2*b*(lam-1)
        candidate=(cost,work,lam)
        if best is None or candidate<best:best=candidate
    if best is None:raise ValueError('insufficient clean lookup space')
    return best

def plan(n,d,b,cap=None,unary=False):
    h=levels(d)
    sizes=[n]+[n<<j for j in range(h)]
    if unary:
        parts=[(4*max(0,L-2),b+max(0,levels(L)-1),1) for L in sizes]
    else:parts=[select_plan(L,b,cap) for L in sizes]
    return dict(widths=[p[2] for p in parts],lookup_toffoli=sum(p[0] for p in parts),
        lookup_work=max(p[1] for p in parts),key_word_reads=2*(h+1),key_words=n*d,query_words=d-1,
        ry=2*(h+1)*b+d-1,extra_control_toffoli=2*(h+1)*b,extra_control_ry=d-1,
        logical_peak_oracle=levels(n)+h+1+max(p[1] for p in parts)+2)

def dagger(seq):
    return [(name,loc,-v if name=='ry' else v) for name,loc,v in reversed(seq)]

def unary_words(words,addr,bank,anc,b):
    """QROM via binary prefix flags. The top address wire doubles as the first flag."""
    gates=[]
    def emit(name,*wire):gates.append((name,wire,0.))
    def visit(i,depth,flag):
        if depth==len(addr):
            for p,value in enumerate(words[i]):
                for bit in range(b):
                    if (int(value)>>bit)&1:
                        target=bank[p*b+bit]
                        if flag is None:emit('x',target)
                        else:emit('cx',flag,target)
            return
        x=addr[depth]
        if depth==0:
            emit('x',x);visit(2*i,1,x);emit('x',x);visit(2*i+1,1,x)
        else:
            temp=anc[depth-1]
            emit('ccx',flag,x,temp)
            emit('cx',temp,flag)
            visit(2*i,depth+1,flag)
            emit('cx',temp,flag)
            visit(2*i+1,depth+1,temp)
            emit('ccx',flag,x,temp)
    visit(0,0,None)
    return gates

def lookup(values,addr,work,b,lam):
    """Load a full block then route the selected word to the first b wires."""
    s=levels(lam)
    hi=addr[:len(addr)-s]
    bank=work[:b*lam]
    seq=unary_words(np.asarray(values).reshape(-1,lam),hi,bank,work[b*lam:],b)
    for j,control in enumerate(addr[len(addr)-s:]):
        half=lam>>(j+1)
        for i in range(half*b):
            x,y=bank[i],bank[i+half*b]
            seq.extend([('cx',(x,y),0.),('ccx',(control,y,x),0.),('cx',(x,y),0.)])
    return seq

def cry(theta,ctrl,target):
    # Controlled Ry(2*theta) with an exact inverse and no address-dependent phase.
    return [('ry',(target,),theta),('cx',(ctrl,target),0.),('ry',(target,),-theta),('cx',(ctrl,target),0.)]

def ucry(angles,controls,target,external=None):
    """Gray-code uniformly controlled Ry(2 theta) for fixed query amplitudes."""
    v=np.asarray(angles).ravel()
    count=len(v)
    seq=[]
    for i in range(count):
        g=i^(i>>1)
        nxt=(i+1)%count
        flip=g^(nxt^(nxt>>1))
        a=sum((-1)**((k&g).bit_count())*v[k] for k in range(count))/count
        if external is None:seq.append(('ry',(target,),float(2*a)))
        else:seq+=cry(float(a),external,target)
        if flip:seq.append(('cx',(controls[-flip.bit_length()],target),0.))
    return seq

def circuit(q,k,c,b,controlled=False,cap=None):
    """Return gates of Uq† Uk, with MSB-first index wires and clean scratch."""
    f,kt,qt,M=block_parameters(q,k,c,b)
    n,d=k.shape
    p=plan(n,d,b,cap)
    a,h=levels(n),levels(d)
    index=list(range(a))
    data=list(range(a,a+h))
    flag=a+h
    work=list(range(flag+1,flag+1+p['lookup_work']))
    ctrl=work[-1]+1 if controlled else None
    tmp=ctrl+1 if controlled else None
    gates=[]
    for level,table in enumerate([f]+kt):
        addr=index+data[:max(0,level-1)]
        target=flag if level==0 else data[level-1]
        lu=lookup(table.ravel(),addr,work,b,p['widths'][level])
        gates+=lu
        for i in range(b):
            x=work[i]
            if controlled:gates.append(('ccx',(ctrl,x,tmp),0.))
            gates+=cry(2*np.pi*2**(i-b),tmp if controlled else x,target)
            if controlled:gates.append(('ccx',(ctrl,x,tmp),0.))
        gates+=dagger(lu)
    query=[]
    for j,t in enumerate(qt):
        query+=ucry(decode(t,b),data[:j],data[j],ctrl)
    gates+=dagger(query)
    return gates,(tmp if controlled else work[-1])+1,ctrl

def simulate(gates,width,initial):
    """Small real state-vector backend. Wire zero is the most significant index bit."""
    v=np.array(initial,float).reshape(-1).copy()
    if len(v)!=2**width:raise ValueError('state dimension')
    idx=np.arange(len(v))
    for op,loc,ang in gates:
        mask=1<<(width-1-loc[-1])
        if op=='ry':
            a=v.reshape(-1,2,mask)
            x=a[:,0].copy();y=a[:,1].copy()
            p=math.cos(ang/2);s=math.sin(ang/2)
            a[:,0]=p*x-s*y
            a[:,1]=s*x+p*y
        else:
            cm=sum(1<<(width-1-l) for l in loc[:-1])
            ii=idx[(idx&(cm|mask))==cm]
            v[ii],v[ii|mask]=v[ii|mask],v[ii]
    return v

def qasm(gates,width):
    lines=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{width}];']
    for op,loc,theta in gates:
        gate=f'ry({theta:.17g})' if op=='ry' else op
        lines.append(gate+' '+','.join(f'q[{w}]' for w in loc)+';')
    return '\n'.join(lines)+'\n'
