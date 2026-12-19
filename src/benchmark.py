import time, os, platform, sys
import numpy as np, psutil


def benchmark(model, X, artifact):
    sample = X.iloc[: min(100, len(X))]
    model.predict(sample.iloc[:1])
    batch = []
    single = []
    for _ in range(5):
        t = time.perf_counter()
        model.predict(sample)
        batch.append((time.perf_counter() - t) * 1000 / len(sample))
    for _ in range(20):
        t = time.perf_counter()
        model.predict(sample.iloc[:1])
        single.append((time.perf_counter() - t) * 1000)
    return {
        "batch_ms_per_record": float(np.median(batch)),
        "single_ms_median": float(np.median(single)),
        "single_ms_p95": float(np.percentile(single, 95)),
        "artifact_bytes": artifact.stat().st_size,
        "process_rss_mb": psutil.Process(os.getpid()).memory_info().rss / 2**20,
        "benchmark_batch_n": len(sample),
        "benchmark_repeats": 5,
        "benchmark_single_repeats": 20,
    }
