# H100 Spot smoke test

Date: 2026-03-19
Project: `buffed-by-ai`
Goal: launch the cheapest possible 1x H100 Spot VM for a minimal `nvidia-smi` check, then delete it immediately

## Launch config

- Machine type: `a3-highgpu-1g`
- Provisioning model: `SPOT`
- Image family: `ubuntu-accelerator-2204-amd64-with-nvidia-570`
- Image project: `ubuntu-os-accelerator-images`
- Network: no external IP (`--no-address`)
- Service account: none
- Scopes: none
- Termination backstop: `--max-run-duration=15m --instance-termination-action=DELETE`

## Zone attempts

- `us-central1-a`: stockout
- `us-central1-b`: stockout
- `us-central1-c`: success

## Result

The VM booted and the startup script ran `nvidia-smi` successfully on first attempt.

```text
Thu Mar 19 22:15:50 2026
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 570.211.01             Driver Version: 570.211.01     CUDA Version: 12.8     |
|-----------------------------------------+------------------------+----------------------|
|   0  NVIDIA H100 80GB HBM3          On  |   00000000:04:00.0 Off |                    0 |
| N/A   33C    P0             70W /  700W |       0MiB /  81559MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
```

Completion marker from serial output:

```text
SMOKE_DONE 2026-03-19T22:15:50+00:00
```

## Cleanup verification

The launcher issued an explicit delete after observing the completion marker:

```text
Deleted [https://www.googleapis.com/compute/v1/projects/buffed-by-ai/zones/us-central1-c/instances/h100-spot-smoke-20260319-221340-13804].
VERIFY_INSTANCE GONE
VERIFY_DISKS GONE
```

An additional explicit delete attempt made afterward returned `RESOURCE_NOT_FOUND`, confirming the instance had already been removed.

## Caveat

No VM resources remained after completion, but GCP control-plane audit logs and operation history still exist and are not client-erasable.
