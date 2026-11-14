"""Batch-one CUDA measurements of the frozen ASL checkpoints."""
from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torchvision

from src.data.inspect_dataset import check_ancestry
from src.data.pipeline import ASLDataset
from src.data.trainval import verify_train_val_bundle
from src.evaluate import ROOT, read_json, sha256, write_json
from src.training.checkpoint import load_checkpoint

MODELS = ("custom_cnn", "resnet18", "mobilenet_v3_small")
ORDERS = (
    MODELS, MODELS[1:] + MODELS[:1], MODELS[2:] + MODELS[:2],
    tuple(reversed(MODELS)), (MODELS[1], MODELS[0], MODELS[2]), (MODELS[0], MODELS[2], MODELS[1]),
)
FREEZE = ROOT / "results/evaluation/20261026/frozen_v2_test_run01/freeze_manifest.json"
PROTOCOL = {
    "expected_claim": "Observed batch-one FP32 eager forward latency on this RTX 2050 under one preset configuration; no architecture-optimality, deployment, CPU-speed, or webcam-FPS claim.",
    "sessions": 6, "session_orders": ORDERS, "host_iterations": 300,
    "cuda_event_iterations": 200, "offline_context_iterations": 50,
    "warmup_min_iterations": 200, "warmup_min_seconds": 2.0,
    "batch_size": 1, "input_shape": [1, 3, 224, 224], "dtype": "float32", "layout": "NCHW",
    "device": "cuda:0", "intraop_threads": 4, "interop_threads": 1,
    "model_mode": "eval + torch.inference_mode", "autocast": False, "torch_compile": False,
    "cudnn_benchmark": False, "cudnn_deterministic": True, "allow_tf32": False,
    "host_boundary": "synchronize before clock; perf_counter_ns; model(input already on GPU); synchronize; stop clock. Excludes load/decode/preprocessing/transfers/output checks and profiler.",
    "cuda_event_boundary": "Separate pass: same-stream start event; forward; end event; end-event synchronization; elapsed_time. Not subtracted from host latency.",
    "offline_context_boundary": "Separate warm-cache pass: file read + SHA256 + JPEG decode + deterministic preprocessing + host-to-device + forward + argmax + device-to-host + synchronization. This is a dataset-image path, not a webcam pipeline.",
    "fps_definition": "Model-only serial FPS = 1000 / mean synchronized host forward milliseconds within a session; headline FPS is median across six session FPS values.",
    "uncertainty": "Median of six session p50 values, observed min/max, and percentile bootstrap 95% CI over sessions (10,000 draws, seed 42). Conditional on this shared machine and preset configuration, not a population guarantee.",
    "optimization_status": "Shared eager baseline, not per-model inference-engine tuning; model adoption/optimal implementation comparisons remain inconclusive.",
}


def command(args: list[str]) -> dict:
    result = subprocess.run(args, capture_output=True, text=True, errors="replace")
    return {"command": args, "returncode": result.returncode, "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}


def windows_load() -> dict:
    script = """$c=Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter \"Name='_Total'\";
$s=Get-CimInstance Win32_PerfFormattedData_PerfOS_System;
$o=Get-CimInstance Win32_OperatingSystem;
$p=Get-CimInstance Win32_PerfFormattedData_PerfProc_Process | Where-Object {$_.Name -notin @('Idle','_Total')} | Sort-Object PercentProcessorTime -Descending | Select-Object -First 8 Name,IDProcess,PercentProcessorTime;
@{cpu_percent=$c.PercentProcessorTime;queue_length=$s.ProcessorQueueLength;free_ram_mib=$o.FreePhysicalMemory/1024;processes=$p} | ConvertTo-Json -Depth 4"""
    return command(["powershell", "-NoProfile", "-Command", script])


def gpu_load() -> dict:
    return command(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks.mem", "--format=csv"])


def host_forward(model, inputs, clock=time.perf_counter_ns):
    torch.cuda.synchronize(inputs.device)
    start = clock()
    logits = model(inputs)
    torch.cuda.synchronize(inputs.device)
    return logits, (clock() - start) / 1e6


def summarize(samples) -> dict:
    a = np.asarray(samples, dtype=float)
    return {"count": len(a), "mean_ms": float(a.mean()), "p50_ms": float(np.median(a)),
            "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)),
            "std_ms": float(a.std(ddof=1)), "min_ms": float(a.min()), "max_ms": float(a.max())}


def across_sessions(values: list[float]) -> dict:
    a = np.asarray(values)
    rng = np.random.default_rng(42)
    medians = np.median(rng.choice(a, size=(10000, len(a)), replace=True), axis=1)
    return {"session_count": len(a), "median": float(np.median(a)), "min": float(a.min()),
            "max": float(a.max()), "bootstrap_95ci": np.percentile(medians, [2.5, 97.5]).tolist()}


def checked_output(logits, reference):
    value = logits.detach().cpu()
    if value.shape != (1, 27) or not bool(torch.isfinite(value).all()) or not torch.allclose(value, reference, rtol=1e-5, atol=1e-6):
        raise RuntimeError("Inference output shape, finiteness, or repeatability check failed")
    return float(value.sum())


def timed_work_proof(model, inputs) -> dict:
    active = False
    calls = []
    def clock():
        nonlocal active
        active = not active
        return time.perf_counter_ns()
    def hook(module, args, output):
        calls.append(active)
    handles = [model.register_forward_hook(hook)]
    head = [m for m in model.modules() if isinstance(m, torch.nn.Linear)][-1]
    handles.append(head.register_forward_hook(hook))
    try:
        value, _ = host_forward(model, inputs, clock=clock)
    finally:
        for handle in handles:
            handle.remove()
    if calls != [True, True] or value.shape != (1, 27) or not bool(torch.isfinite(value).all()):
        raise RuntimeError("Forward/head did not execute between the timing clocks")
    other = model(inputs + 0.125)
    if torch.equal(value, other):
        raise RuntimeError("Input perturbation did not affect logits")
    return {"root_and_head_forward_inside_clocks": True, "hook_events": calls,
            "input_perturbation_changes_logits": True, "instrumented_samples_reported_as_latency": False}


def profile_model(model, inputs) -> dict:
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            with torch.profiler.profile(activities=activities, record_shapes=True) as profiler:
                for _ in range(12):
                    host_forward(model, inputs)
            error = None
        except RuntimeError as exc:
            error = repr(exc)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profiler:
                for _ in range(12):
                    host_forward(model, inputs)
    entries = [{"operator": e.key, "calls": e.count, "self_cpu_us": e.self_cpu_time_total,
                "self_device_us": getattr(e, "self_device_time_total", 0)} for e in profiler.key_averages()]
    return {"profiled_forwards": 12, "timings_excluded_from_benchmark": True, "error": error,
            "warnings": [str(w.message) for w in captured],
            "cuda_operator_timing_available": any(e["self_device_us"] > 0 for e in entries),
            "top_cpu_self": sorted(entries, key=lambda e: e["self_cpu_us"], reverse=True)[:15],
            "top_device_self": sorted(entries, key=lambda e: e["self_device_us"], reverse=True)[:15],
            "forward_source": inspect.getsourcefile(type(model)),
            "forward_line": inspect.getsourcelines(type(model).forward)[1]}


def warmup(model, inputs) -> dict:
    count = 0
    started = time.perf_counter()
    while count < PROTOCOL["warmup_min_iterations"] or time.perf_counter() - started < PROTOCOL["warmup_min_seconds"]:
        value = model(inputs)
        torch.cuda.synchronize(inputs.device)
        count += 1
    if not bool(torch.isfinite(value).all()):
        raise RuntimeError("Warm-up produced non-finite logits")
    return {"iterations": count, "seconds": time.perf_counter() - started}


def session(model_id, round_id, frozen, inputs, dataset, output):
    path = Path(frozen["models"][model_id]["checkpoint"])
    handle, metadata = load_checkpoint(path, map_location=inputs.device)
    model = handle.model.eval()
    with torch.inference_mode():
        warm = warmup(model, inputs)
        reference = model(inputs).cpu()
        host, events, context = [], [], []
        checksum = 0.0
        before = gpu_load()
        cpu_start, wall_start = time.process_time(), time.perf_counter()
        for _ in range(PROTOCOL["host_iterations"]):
            logits, ms = host_forward(model, inputs)
            host.append(ms)
            checksum += checked_output(logits, reference)
        host_wall, host_cpu = time.perf_counter() - wall_start, time.process_time() - cpu_start
        start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(PROTOCOL["cuda_event_iterations"]):
            torch.cuda.synchronize(inputs.device)
            start_event.record()
            logits = model(inputs)
            end_event.record()
            end_event.synchronize()
            events.append(start_event.elapsed_time(end_event))
            checksum += checked_output(logits, reference)
        for _ in range(PROTOCOL["offline_context_iterations"]):
            torch.cuda.synchronize(inputs.device)
            started = time.perf_counter_ns()
            sample, _ = dataset[0]
            logits = model(sample.unsqueeze(0).to(inputs.device))
            prediction = int(logits.argmax(1).cpu())
            torch.cuda.synchronize(inputs.device)
            context.append((time.perf_counter_ns() - started) / 1e6)
            checksum += checked_output(logits, reference)
            if prediction != int(reference.argmax(1)):
                raise RuntimeError("Offline path prediction differs from model-only reference")
    summary = {"model": model_id, "round": round_id, "warmup": warm, "host": summarize(host),
               "cuda_events": summarize(events), "offline_context": summarize(context),
               "model_only_fps": 1000 / float(np.mean(host)), "failures": 0,
               "checked_forwards": len(host) + len(events) + len(context), "output_checksum": checksum,
               "host_pass_process_cpu_seconds": host_cpu, "host_pass_wall_seconds_including_checks": host_wall,
               "process_cpu_percent_one_core_scale": 100 * host_cpu / host_wall,
               "gpu_before": before, "gpu_after": gpu_load()}
    write_json(output / f"session_{round_id:02d}_{model_id}.json", {**summary, "host_ms": host, "cuda_event_ms": events, "offline_context_ms": context})
    del handle, model, logits, reference
    torch.cuda.empty_cache()
    print(json.dumps({"round": round_id, "model": model_id, "host_p50_ms": summary["host"]["p50_ms"], "fps": summary["model_only_fps"], "failures": 0}), flush=True)
    return summary


def run(output):
    output = output.absolute()
    check_ancestry(output)
    output = output.resolve()
    for protected in (ROOT / "archive", ROOT / "data", ROOT / "results/model_stage", ROOT / "results/evaluation"):
        if output == protected or output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError("Benchmark output overlaps data or frozen experiments")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", PROTOCOL)
    frozen = read_json(FREEZE)
    pins = frozen["protected_sha256"]
    changed = [p for p, digest in pins.items() if sha256(Path(p)) != digest]
    if changed:
        raise ValueError(f"Frozen artifacts changed: {changed}")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("This protocol targets CUDA; no automatic CPU substitution")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42)
    verified = verify_train_val_bundle(Path(frozen["training_bundle"]))
    row = sorted(verified.val_rows, key=lambda r: (int(r["class_id"]), r["relative_path"]))[0]
    dataset = ASLDataset(ROOT / "archive", [row], is_train=False, config=frozen["preprocessing"])
    image, _ = dataset[0]
    inputs = image.unsqueeze(0).to("cuda:0")
    hardware_script = "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json"
    environment = {"os": platform.platform(), "python": platform.python_version(), "torch": str(torch.__version__),
                   "torchvision": torchvision.__version__, "numpy": np.__version__, "cuda_runtime": torch.version.cuda,
                   "cudnn_version": torch.backends.cudnn.version(), "threads": torch.get_num_threads(),
                   "interop_threads": torch.get_num_interop_threads(), "logical_cpus": os.cpu_count(),
                   "cpu": command(["powershell", "-NoProfile", "-Command", hardware_script]),
                   "power_plan": command(["powercfg", "/getactivescheme"]), "gpu": gpu_load(),
                   "gpu_processes": command(["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv"]),
                   "gpu_properties": {"name": torch.cuda.get_device_name(0), "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                                      "compute_capability": list(torch.cuda.get_device_capability(0))},
                   "input_row": row, "input_tensor_sha256": __import__('hashlib').sha256(image.numpy().tobytes()).hexdigest(),
                   "freeze_manifest": str(FREEZE), "freeze_manifest_sha256": sha256(FREEZE),
                   "benchmark_source_sha256": sha256(Path(__file__)),
                   "command": [sys.executable, "-B", "-m", "src.benchmark", "--output", str(output)]}
    write_json(output / "environment.json", environment)
    inventories, profiles = {}, {}
    for mid in MODELS:
        checkpoint = Path(frozen["models"][mid]["checkpoint"])
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        handle, metadata = load_checkpoint(checkpoint, map_location=inputs.device)
        model = handle.model.eval()
        inventories[mid] = {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
                            "file_size_bytes": checkpoint.stat().st_size, "file_size_mib": checkpoint.stat().st_size / 2**20,
                            "top_level_contents": list(payload), "metadata_keys": list(payload['metadata']),
                            "state_dict_tensors": len(payload['state_dict']),
                            "state_dict_tensor_bytes": sum(t.numel()*t.element_size() for t in payload['state_dict'].values()),
                            "total_parameters": sum(p.numel() for p in model.parameters()),
                            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                            "parameter_bytes": sum(p.numel()*p.element_size() for p in model.parameters()),
                            "buffer_bytes": sum(p.numel()*p.element_size() for p in model.buffers()),
                            "note": "Trainable count reflects requires_grad flags; eval/inference_mode computes no gradients. Frozen best files contain metadata and state_dict, not optimizer/scheduler state."}
        with torch.inference_mode():
            warmup(model, inputs)
            profiles[mid] = {"work_proof": timed_work_proof(model, inputs), "profile": profile_model(model, inputs)}
        write_json(output / f"profile_{mid}.json", profiles[mid])
        del payload, handle, model
        torch.cuda.empty_cache()
    write_json(output / "checkpoint_inventory.json", inventories)
    sessions, loads = [], []
    try:
        for i, order in enumerate(ORDERS, 1):
            before = windows_load()
            for mid in order:
                sessions.append(session(mid, i, frozen, inputs, dataset, output))
            loads.append({"round": i, "before": before, "after": windows_load()})
            write_json(output / "system_load_sessions.json", loads)
        aggregate = {}
        for mid in MODELS:
            values = [s for s in sessions if s['model']==mid]
            aggregate[mid] = {"host_p50_ms": across_sessions([s['host']['p50_ms'] for s in values]),
                              "cuda_event_p50_ms": across_sessions([s['cuda_events']['p50_ms'] for s in values]),
                              "model_only_fps": across_sessions([s['model_only_fps'] for s in values]),
                              "offline_context_p50_ms": across_sessions([s['offline_context']['p50_ms'] for s in values]),
                              "failures": sum(s['failures'] for s in values),
                              "checked_forwards": sum(s['checked_forwards'] for s in values),
                              "pooled_host": summarize([v for s in values for v in read_json(output / f"session_{s['round']:02d}_{mid}.json")['host_ms']])}
        changed = [p for p, digest in pins.items() if sha256(Path(p)) != digest]
        if changed or sha256(FREEZE) != environment['freeze_manifest_sha256']:
            raise RuntimeError(f"Frozen inputs changed during benchmark: {changed}")
        write_json(output / "benchmark_report.json", {"status": "completed", "aggregate": aggregate,
                   "protocol": PROTOCOL, "checkpoint_inventory": inventories, "frozen_inputs_unchanged": True,
                   "work_proofs": {mid: profiles[mid]['work_proof'] for mid in MODELS},
                   "limitations": ["Shared Windows laptop with background applications and Balanced power plan; no exclusive device or locked GPU clocks.",
                                   "Per-process GPU memory/accounting can be N/A under WDDM; device utilization samples are not a kernel utilization profile.",
                                   "CPU performance, webcam pipeline FPS, and per-model optimal inference configurations were not benchmarked; these comparisons are inconclusive."],
                   "optimization_or_adoption_verdict": "inconclusive; no inference-engine tuning or complete webcam pipeline measured",
                   "sessions": sessions})
    except (Exception, KeyboardInterrupt) as exc:
        write_json(output / "failure_report.json", {"error": repr(exc), "completed_sessions": sessions})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
