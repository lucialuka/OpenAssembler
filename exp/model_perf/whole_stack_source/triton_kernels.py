"""Independent fixed-config Triton implementations, without OA imports/tuning."""
import triton
import triton.language as tl

@triton.jit
def residual(X,R,Y,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);m=i<N
    x=tl.load(X+i,m,0)+tl.load(R+i,m,0)
    tl.store(Y+i,tl.maximum(x,0),m)

@triton.jit
def residual_bwd(X,R,DY,DX,DR,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);m=i<N
    x=tl.load(X+i,m,0)+tl.load(R+i,m,0)
    g=tl.where(x>0,tl.load(DY+i,m,0),0)
    tl.store(DX+i,g,m);tl.store(DR+i,g,m)

@triton.jit
def energy(X,Y,W:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);col=tl.arange(0,B)
    x=tl.load(X+row*W+col,col<W,0)
    tl.store(Y+row,tl.sum(x*x,0)/W)

@triton.jit
def energy_bwd(X,DY,DX,N:tl.constexpr,W:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);m=i<N
    y=2*tl.load(X+i,m,0)*tl.load(DY+i//W,m,0)/W
    tl.store(DX+i,y,m)

@triton.jit
def swiglu(X,Y,N:tl.constexpr,W:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);m=i<N;p=(i//W)*(2*W)+i%W
    g=tl.load(X+p,m,0);v=tl.load(X+p+W,m,0)
    tl.store(Y+i,g*v/(1+tl.exp(-g)),m)

@triton.jit
def swiglu_bwd(X,DY,DP,N:tl.constexpr,W:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);m=i<N;p=(i//W)*(2*W)+i%W
    g=tl.load(X+p,m,0);v=tl.load(X+p+W,m,0);d=tl.load(DY+i,m,0);s=1/(1+tl.exp(-g))
    tl.store(DP+p,d*v*s*(1+g*(1-s)),m);tl.store(DP+p+W,d*g*s,m)

@triton.jit
def rms(X,W,Y,D:tl.constexpr,EPS:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);i=tl.arange(0,B);m=i<D
    x=tl.load(X+row*D+i,m,0);w=tl.load(W+i,m,0)
    scale=tl.rsqrt(tl.sum(x*x,0)/D+EPS)
    tl.store(Y+row*D+i,x*scale*w,m)

@triton.jit
def bag(TABLE,IDS,OFF,Y,N:tl.constexpr,W:tl.constexpr,B:tl.constexpr):
    b=tl.program_id(0);c=tl.arange(0,B);m=c<W
    start=tl.load(OFF+b);end=tl.load(OFF+b+1);acc=tl.full((B,),0,tl.float32)
    for p in range(start,end):
        idx=tl.load(IDS+p);acc+=tl.load(TABLE+idx*W+c,m,0)
    tl.store(Y+b*W+c,acc/tl.maximum(end-start,1),m)

@triton.jit
def bag_bwd(IDS,OFF,DY,DT,N:tl.constexpr,W:tl.constexpr,B:tl.constexpr):
    b=tl.program_id(0);c=tl.arange(0,B);m=c<W
    start=tl.load(OFF+b);end=tl.load(OFF+b+1)
    d=tl.load(DY+b*W+c,m,0)/tl.maximum(end-start,1)
    for p in range(start,end):
        idx=tl.load(IDS+p);tl.atomic_add(DT+idx*W+c,d,m)

@triton.jit
def distance(X,Y,N:tl.constexpr,D:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);m=i<N*N;r=i//N;c=i%N
    v=tl.full((B,),0,tl.float32)
    for d in range(D):
        delta=tl.load(X+r*D+d,m,0)-tl.load(X+c*D+d,m,0);v+=delta*delta
    tl.store(Y+i,v,m)

@triton.jit
def linear_anchor(A,W,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr):
    r=tl.program_id(0)*32+tl.arange(0,32)
    c=tl.program_id(1)*64+tl.arange(0,64)
    k=tl.arange(0,32);acc=tl.full((32,64),0,tl.float32)
    for start in range(triton.cdiv(K,32)):
        kk=start*32+k
        a=tl.load(A+r[:,None]*K+kk[None,:],(r[:,None]<M)&(kk[None,:]<K),0)
        w=tl.load(W+c[None,:]*K+kk[:,None],(c[None,:]<N)&(kk[:,None]<K),0)
        acc+=tl.dot(a,w,input_precision='ieee')
    tl.store(Y+r[:,None]*N+c[None,:],acc,(r[:,None]<M)&(c[None,:]<N))

def launcher(case,args):
    n=case['n'];w=case.get('width');name=case['name'];grid=(triton.cdiv(n,256),)
    if name=='residual_relu':return lambda:residual[grid](*args[:3],n,256,num_warps=4,enable_fp_fusion=False)
    if name=='residual_relu_backward':return lambda:residual_bwd[grid](*args[:5],n,256,num_warps=4,enable_fp_fusion=False)
    if name=='energy_pool':return lambda:energy[(case['rows'],)](*args[:2],w,triton.next_power_of_2(w),num_warps=4,enable_fp_fusion=False)
    if name=='energy_pool_backward':return lambda:energy_bwd[grid](*args[:3],n,w,256,num_warps=4,enable_fp_fusion=False)
    if name=='swiglu':return lambda:swiglu[grid](*args[:2],n,w,256,num_warps=4,enable_fp_fusion=False)
    if name=='swiglu_backward':return lambda:swiglu_bwd[grid](*args[:3],n,w,256,num_warps=4,enable_fp_fusion=False)
    if name=='rmsnorm':return lambda:rms[(case['rows'],)](*args[:3],w,case['epsilon'],triton.next_power_of_2(w),num_warps=4,enable_fp_fusion=False)
    if name=='bag_mean':return lambda:bag[(case['rows'],)](*args[:4],n,w,triton.next_power_of_2(w),num_warps=4,enable_fp_fusion=False)
    if name=='bag_mean_backward':return lambda:bag_bwd[(case['rows'],)](*args[:4],n,w,triton.next_power_of_2(w),num_warps=4,enable_fp_fusion=False)
    if name=='squared_distance':return lambda:distance[grid](*args[:2],case['count'],case['dimensions'],256,num_warps=4,enable_fp_fusion=False)
    if name=='linear_anchor':return lambda:linear_anchor[(triton.cdiv(case['m'],32),triton.cdiv(case['output_width'],64))](*args[:3],case['m'],case['output_width'],case['k'],num_warps=4,enable_fp_fusion=False)
    raise KeyError(name)
