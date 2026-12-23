"""Shared study design and archive schema. No GPU dependencies."""
LENGTHS = (256, 512, 1024, 2048, 4096, 8192, 16384)
SWEEP = (256, 1024, 4096)
GRID = ("norm", "geo25", "geo50", "geo75", "t125", "t250", "t500", "t750",
        "t875", "t925", "t975", "native")
FIELDS = ("min", "max", "logZ", "B", "entropy", "pmax", "beta", "scale",
          "raw_logZ", "logZ_lower")
METRICS = ("mean_tv", "linear_tv", "mean_rmse", "linear_rmse", "norm_z",
           "guard_fraction", "min_weight", "native_ratio", "taylor_tv_bound")
COLUMNS = ("nll", "delta_native", "tv_native", "match_native", "hidden_native",
           "delta_mean", "tv_mean", "match_mean", "hidden_mean",
           "delta_linear", "tv_linear", "match_linear", "hidden_linear")
