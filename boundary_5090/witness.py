"""Constructive balanced recall example, evaluated without dense identity maps."""
import argparse
import csv
import math

import torch

from design import RESULTS


def problem(m, device):
    """m balanced memory cells plus one query. Query each of the 16 classes."""
    if m < 16 or m % 16:
        raise ValueError("Expected a positive multiple of 16")
    d = 16
    n = m+1
    labels = torch.arange(d,device=device)
    # Unit centered simplex vertices scaled by 1/sqrt(2) in the value subspace.
    values = (torch.eye(d,dtype=torch.float64,device=device)-1/d)/math.sqrt(2*(1-1/d))
    v = torch.cat([values.repeat(m//d,1),values.new_zeros(1,d)])
    z = values.new_zeros((d,n))
    delta = 1/(math.sqrt(2)*n)
    z[labels,labels] = delta
    amplitude = math.expm1(delta)/(n+math.expm1(delta))
    return z,v,labels,amplitude*values


def success(x,y):
    return (x.argmax(-1)==y).double().mean().item()


@torch.inference_mode()
def test(m,device,draws=4096):
    z,v,y,target = problem(m,device)
    n = m+1
    total = z.expm1()
    expected = total@v/(n+total.sum(1,True))
    torch.testing.assert_close(expected,target,rtol=1e-12,atol=0)
    torch.testing.assert_close(z.softmax(-1)@v,target,rtol=1e-8,atol=1e-14)
    torch.testing.assert_close(v.sum(0),torch.zeros_like(v[0]),atol=1e-10,rtol=0)
    linear = z@v/(n+z.sum(1,True))
    assert success(linear,y)==success(expected,y)==1
    levels = target.topk(2).values
    gap = (levels[:,0]-levels[:,1]).mean().item()
    result = dict(tokens=n,score=z.max().item(),norm=target[0].norm().item(),margin=gap,
                  l2_boundary=gap/math.sqrt(2),squared_length_gain=gap*n*n,
                  analytic_accuracy=1.,linear_accuracy=1.,uniform_accuracy=1/16)
    for dtype,name in [(torch.float64,"fp64"),(torch.float32,"fp32"),(torch.bfloat16,"bf16")]:
        a,b = z.to(dtype),v.to(dtype)
        den = a.expm1()
        estimates = dict(dense=a.softmax(-1)@b,stable=den@b/(n+den.sum(1,True)))
        for rule,estimate in estimates.items():
            result[f"{rule}_{name}"] = success(estimate,y)
            result[f"{rule}_{name}_rel_error"] = ((estimate.double()-target).norm()/target.norm()).item()
    gen = torch.Generator(device=device).manual_seed(82846)
    eps = torch.randn((draws,16,16),device=device,dtype=torch.float64,generator=gen)
    # Known zero-sum values permit the constant term to be dropped exactly.
    for sigma in (1e-10,1e-8,1e-6,1e-4):
        result[f"noise_{sigma:g}"] = success(target+sigma*eps,y)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-test",action="store_true")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    ns = (16,64,256,1024,4096,16384,65536)
    rows = [test(n,"cpu" if args.cpu_test else "cuda") for n in ns]
    for r in rows:
        print(r["tokens"],r["margin"],r["dense_fp32"],r["stable_fp32"],r["noise_1e-06"])
    if not args.cpu_test:
        RESULTS.mkdir(exist_ok=True)
        with (RESULTS/"witness.csv").open("w",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__=="__main__":
    main()
