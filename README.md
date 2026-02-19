# Azure Cognitive Containers Benchmark Runbook

This repo contains scripts to run and benchmark Azure AI Language PII containers on a GPU VM.

## 1) Prerequisites

- Azure subscription with GPU quota for `Standard_NC40ads_H100_v5`
- Azure CLI logged in (`az login`)
- Docker installed on the Ubuntu VM
- Python 3.10+ on the machine where you run benchmark scripts

## 2) Configure environment variables

Create local env file from sample:

```bash
cp .env.sample .env
```

Populate these values in `.env`:

- `AZURE_BILLING_ENDPOINT`
- `AZURE_CONTAINER_API_KEY`
- `AZURE_LANGUAGE_ENDPOINT`
- `AZURE_LANGUAGE_API_KEY`
- `HF_TOKEN`

Load `.env` when needed:

```bash
set -a
source .env
set +a
```

## 3) Create Ubuntu GPU VM (Azure CLI)

```bash
az account set --subscription "<SUBSCRIPTION_ID_OR_NAME>"

RG="rg-h100-ubuntu"
LOCATION="eastus2"
VM_NAME="vm-h100-01"
ADMIN_USER="azureuser"
IMAGE="Canonical:ubuntu-24_04-lts:server:latest"
SIZE="Standard_NC40ads_H100_v5"

az group create --name "$RG" --location "$LOCATION"

az vm create \
  --resource-group "$RG" \
  --name "$VM_NAME" \
  --image "$IMAGE" \
  --size "$SIZE" \
  --admin-username "$ADMIN_USER" \
  --ssh-key-values ~/.ssh/id_rsa.pub \
  --public-ip-sku Standard \
  --storage-sku Premium_LRS

az vm open-port --resource-group "$RG" --name "$VM_NAME" --port 22

PUBLIC_IP=$(az vm show -d -g "$RG" -n "$VM_NAME" --query publicIps -o tsv)
ssh "$ADMIN_USER@$PUBLIC_IP"
```

## 4) Install NVIDIA driver + Docker GPU runtime on VM

On the Ubuntu VM:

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
```

Install NVIDIA Container Toolkit:

```bash
sudo apt update
sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Validate Docker GPU wiring:

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

## 5) Run PII container (single instance)

On the VM, set the required container args (from your `.env` values):

```bash
export AZURE_BILLING_ENDPOINT="<your-billing-endpoint>"
export AZURE_CONTAINER_API_KEY="<your-container-api-key>"
```

Start one GPU container:

```bash
docker run --rm -it --name pii-gpu \
  --gpus all \
  -p 5000:5000 \
  --memory 120g --cpus 28 \
  -e CloudAI__InputUnicodeCharacterLimit=1102000 \
  -e CloudAI__InputDataSettingsByAPI__V3__MaxBatchSize=200 \
  -e CloudAI__PayloadUnicodeCharacterLimit=411524288 \
  mcr.microsoft.com/azure-cognitive-services/textanalytics/pii:gpu \
  Eula=accept \
  Billing="$AZURE_BILLING_ENDPOINT" \
  ApiKey="$AZURE_CONTAINER_API_KEY"
```

Health check:

```bash
curl -sS http://localhost:5000/ready
```

## 6) Run multiple GPU containers (optional)

Use the helper script (requires `.env` in repo root):

```bash
bash ./run_multiple_containers.sh
```

This starts `pii1..pii4` on ports `5001..5004`.

## 7) Run benchmark

From the machine with Python and this repo (or directly on VM):

```bash
python pii_benchmark.py \
  --endpoint http://<VM_OR_HOST_IP>:5000 \
  --input ./out \
  --chunk-kb 10 \
  --max-requests 1 \
  --max-http-requests 1 \
  --parallelism 1 \
  --verbose
```

Higher-load example:

```bash
python pii_benchmark.py \
  --endpoint http://<VM_OR_HOST_IP>:5000 \
  --input ./out \
  --chunk-kb 5 \
  --max-requests 10 \
  --max-http-requests 100 \
  --parallelism 20 \
  --verbose
```

If you want container CPU/memory shown in benchmark output, provide the running container name:

```bash
python pii_benchmark.py \
  --endpoint http://<VM_OR_HOST_IP>:5000 \
  --input ./out \
  --chunk-kb 10 \
  --max-requests 1 \
  --max-http-requests 1 \
  --docker-container pii-gpu \
  --parallelism 1 \
  --verbose
```

## 8) Quick troubleshooting

- `nvidia-smi` fails: driver/module issue; reinstall driver and reboot.
- Docker GPU test fails: re-run `nvidia-ctk runtime configure --runtime=docker` and restart Docker.
- PII requests fail with auth errors: confirm `Billing` and `ApiKey` values.
- Benchmark can’t connect: verify NSG/firewall and target IP/port reachability.

## 9) Related files

- `gpu_vm_config.md`: detailed GPU/driver verification steps
- `run_multiple_containers.sh`: starts 4 GPU containers using `.env`
- `pii_benchmark.py`: load/throughput benchmark script
- `run_pii_detection.py`: single-request test utility