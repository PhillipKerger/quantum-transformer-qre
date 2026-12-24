"""Study grid shared by the GPU jobs and offline report."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT/"tmp"
RESULTS = HERE/"results"
SEEDS = (1701,1702,1703)
LENGTHS = (64,128,256,512,1024)
RADII = {"R0125":.125,"R025":.25,"R05":.5,**{f"R{i}":float(i) for i in (1,2,4,8,16,32)}}
ESCAPE = ("FFcenter","FFgain","SScenter","SSgain","SSdiff","R1center")
CONTROLS = ("mean","FF","SS","standard")
FP32 = ("FF","SS","SSgain","standard")
LM_BOUNDARY = ("R1","R4","R8","R16","SSgain")
SCALING = ("FF","R1","standard")
BASE = "d10w512"
SHAPES = {f"d{d:02d}w{w}": (d,w,w//64)
          for d,w in ((6,256),(10,256),(6,512),(10,512),(14,768))}
TASKS = ("paired","aligned","count")
GROUPS = ("radius","escape","precision","language","scale")


def jobs(group):
    """Tuples of task, shape, rule and training precision. One fit per seed."""
    if group in ("radius","escape","precision"):
        for task in (("aligned",) if group=="precision" else TASKS):
            for rule in {"radius": RADII,"escape": ESCAPE,"precision": FP32}[group]:
                yield task,"small",rule,group!="precision"
    elif group == "language":
        for rule in LM_BOUNDARY:
            yield "lm",BASE,rule,True
    elif group == "scale":
        for shape in SHAPES:
            if shape != BASE:
                for rule in SCALING:
                    yield "lm",shape,rule,True
    else:
        raise ValueError(group)


def controls():
    for task in (*TASKS,"lm"):
        for mode in CONTROLS:
            yield task,BASE if task=="lm" else "small",mode,True


def key(job):
    task,shape,rule,amp = job
    return f"{shape}-{rule}" + ("" if amp else "-fp32")


def identifier(job,seed):
    return f"{job[0]}_{key(job)}_{seed}"
