# GPU VM Setup and Validation Guide (Ubuntu + Docker)

This guide walks through confirming GPU visibility, installing NVIDIA drivers, validating CUDA at the host level, and enabling GPU support for Docker containers.

---

## Create an Ubuntu H100 VM with Azure CLI

Use this section first to provision a VM with SKU `Standard_NC40ads_H100_v5` (40 vCPUs, 320 GiB RAM).

### Prerequisites

- Azure CLI installed (`az version`)
- Logged in (`az login`)
- Enough regional quota for `NCads H100 v5` family
- A region that supports this SKU

### Step A: Set subscription and variables

```bash
az account set --subscription "<SUBSCRIPTION_ID_OR_NAME>"

RG="rg-h100-ubuntu"
LOCATION="eastus2"
VM_NAME="vm-h100-01"
ADMIN_USER="azureuser"
IMAGE="Canonical:ubuntu-24_04-lts:server:latest"
SIZE="Standard_NC40ads_H100_v5"
```

### Step B: (Optional) Confirm SKU is available in your region

```bash
az vm list-skus \
    --location "$LOCATION" \
    --resource-type virtualMachines \
    --query "[?name=='$SIZE'].{name:name,restrictions:restrictions}" \
    -o table
```

If no row is returned, choose a different region.

### Step C: Create resource group

```bash
az group create --name "$RG" --location "$LOCATION"
```

### Step D: Ensure SSH key exists

```bash
test -f ~/.ssh/id_rsa.pub || ssh-keygen -t rsa -b 4096 -f ~/.ssh/id_rsa -N ""
```

### Step E: Create the VM

```bash
az vm create \
    --resource-group "$RG" \
    --name "$VM_NAME" \
    --image "$IMAGE" \
    --size "$SIZE" \
    --admin-username "$ADMIN_USER" \
    --ssh-key-values ~/.ssh/id_rsa.pub \
    --public-ip-sku Standard \
    --storage-sku Premium_LRS
```

### Step F: Open SSH (port 22)

```bash
az vm open-port --resource-group "$RG" --name "$VM_NAME" --port 22
```

### Step G: Get public IP and connect

```bash
PUBLIC_IP=$(az vm show -d -g "$RG" -n "$VM_NAME" --query publicIps -o tsv)
echo "$PUBLIC_IP"
ssh "$ADMIN_USER@$PUBLIC_IP"
```

After login, continue with the GPU validation steps below.

---

## Confirm the VM can detect an NVIDIA GPU

Run:

```bash
lspci | grep -i nvidia
```

Optional detailed hardware view:

```bash
sudo lshw -C display
```

Expected result:
- You should see an NVIDIA device listed.

If nothing appears:
- The VM likely has no GPU attached (no passthrough/vGPU, or wrong VM SKU/instance type).

---

## Check current NVIDIA driver package status

Run:

```bash
dpkg -l | grep -E 'nvidia-driver|nvidia-dkms|nvidia-utils|cuda-drivers' | grep '^ii'
```

Also check recommended drivers:

```bash
ubuntu-drivers devices
```

Expected result:
- Installed NVIDIA packages are shown by `dpkg`.
- `ubuntu-drivers devices` shows one or more recommended driver versions.

---

## Verify kernel modules are loaded

Run:

```bash
lsmod | grep -E '^nvidia|^nouveau'
```

Then verify kernel-reported NVIDIA driver version:

```bash
cat /proc/driver/nvidia/version 2>/dev/null || echo "No /proc/driver/nvidia/version (module likely not loaded)"
```

Expected result:
- One or more `nvidia` modules appear.
- `nouveau` may indicate the open-source driver is active instead of the NVIDIA proprietary driver.

---

## Validate end-to-end with `nvidia-smi`

Run:

```bash
nvidia-smi
```

Expected result:
- Shows GPU model, driver version, CUDA version, memory usage, and running processes.

If this works, your host GPU stack is mostly healthy.

---

## Install NVIDIA driver (recommended automatic method)

```bash
sudo apt update
sudo apt install -y ubuntu-drivers-common
ubuntu-drivers devices
sudo ubuntu-drivers autoinstall
sudo reboot
```

After reboot:

```bash
nvidia-smi
lsmod | grep nvidia
```

---

## Install explicit server driver (common for datacenter GPUs, e.g., H100)

If you prefer a specific server branch on Ubuntu 24.04:

```bash
sudo apt update
sudo apt install -y nvidia-driver-570-server
sudo reboot
```

Then verify:

```bash
nvidia-smi
```

---

## Troubleshoot when install succeeds but GPU still fails

Check Secure Boot status:

```bash
mokutil --sb-state
```

Check recent kernel logs:

```bash
dmesg -T | grep -iE 'nvidia|secure|mok|module verification' | tail -100
```

Notes:
- Secure Boot can block unsigned kernel modules.
- If Secure Boot is enabled, disable it in VM firmware settings or enroll MOK during driver install.

Useful diagnostics to capture:

```bash
ubuntu-drivers devices
mokutil --sb-state
```

---

## Python CUDA driver API sanity test (no PyTorch required)

This test loads `libcuda.so.1` and enumerates GPUs through the CUDA Driver API.

```bash
python3 - <<'PY'
import ctypes, ctypes.util

libname = ctypes.util.find_library("cuda") or "libcuda.so.1"
print("Trying to load:", libname)
try:
    cuda = ctypes.CDLL(libname)
except OSError as e:
    print("FAIL: could not load CUDA driver library (libcuda.so.1).")
    print("Reason:", e)
    raise SystemExit(1)

cuda.cuInit.argtypes = [ctypes.c_uint]
cuda.cuInit.restype = ctypes.c_int

cuda.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
cuda.cuDeviceGetCount.restype = ctypes.c_int

cuda.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
cuda.cuDeviceGet.restype = ctypes.c_int

cuda.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
cuda.cuDeviceGetName.restype = ctypes.c_int

cuda.cuDeviceComputeCapability.argtypes = [
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_int,
]
cuda.cuDeviceComputeCapability.restype = ctypes.c_int

def ck(code, where):
    if code != 0:
        raise RuntimeError(f"{where} failed with CUDA error code {code}")

ck(cuda.cuInit(0), "cuInit")

count = ctypes.c_int()
ck(cuda.cuDeviceGetCount(ctypes.byref(count)), "cuDeviceGetCount")
print("GPU count:", count.value)

for i in range(count.value):
    dev = ctypes.c_int()
    ck(cuda.cuDeviceGet(ctypes.byref(dev), i), "cuDeviceGet")

    name = ctypes.create_string_buffer(200)
    ck(cuda.cuDeviceGetName(name, len(name), dev.value), "cuDeviceGetName")

    major = ctypes.c_int()
    minor = ctypes.c_int()
    ck(
        cuda.cuDeviceComputeCapability(ctypes.byref(major), ctypes.byref(minor), dev.value),
        "cuDeviceComputeCapability",
    )

    print(
        f"GPU {i}: {name.value.decode(errors='ignore')} "
        f"(compute capability {major.value}.{minor.value})"
    )

print("PASS: CUDA driver API works.")
PY
```

---

## Install and configure NVIDIA Container Toolkit (Docker)

Run once per host:

```bash
sudo apt update
sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Quick Docker GPU validation:

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

Expected result:
- Container prints GPU information.

---

## Run the Microsoft PII container with GPU

```bash
docker run --rm -it \
  --gpus all \
  -p 5000:5000 \
  --memory 200g --cpus 28 \
  mcr.microsoft.com/azure-cognitive-services/textanalytics/pii:gpu \
  Eula=accept \
    Billing=${AZURE_BILLING_ENDPOINT}
```

If the container starts and `nvidia-smi` works both on host and in test containers, GPU integration is correctly configured.