
hugging face token

from .env -> HF_TOKEN


set -a
source .env
set +a

docker run -d --name phi4 \
  --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HF_TOKEN="$HF_TOKEN" \
  vllm/vllm-openai:latest \
  microsoft/phi-4 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 8192 \
  --enforce-eager \
  --host 0.0.0.0 --port 8000


curl -v --http1.1 http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"microsoft/phi-4","messages":[{"role":"user","content":"hi"}],"max_tokens":16}'



docker rm -f phi4

docker run -d --name phi4 \
  --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HF_TOKEN="$HF_TOKEN" \
  vllm/vllm-openai:latest \
  microsoft/phi-4 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 8192 \
  --enable-prefix-caching \
  --enforce-eager \
  --host 0.0.0.0 --port 8000

# FP8

docker run -d --name phi4 \
  --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HF_TOKEN="$HF_TOKEN" \
  vllm/vllm-openai:latest \
  microsoft/phi-4 \
  --dtype bfloat16 \
  --quantization fp8 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 32768  \
  --enable-prefix-caching \
  --enforce-eager \
  --host 0.0.0.0 --port 8000

PII Benchmark Metrics (Phi-4)
+--------------------------------------------+-------------------------+
| Metric                                     | Value                   |
+--------------------------------------------+-------------------------+
| PII container Memory                       | unknown                 |
| PII container CPUs                         | unknown                 |
| Parallelism (concurrent HTTP)              | 128                     |
| Docs per payload (batched into 1 LLM call) | 1                       |
| Per-doc limit (requested)                  | 8192 chars (8 KiB)      |
| Per-doc limit (effective)                  | 8192 chars (cap 125000) |
| Model                                      | microsoft/phi-4         |
| Max tokens                                 | 512                     |
| Temperature                                | 0.0                     |
| Warmup HTTP requests                       | 1                       |
| HTTP requests sent (total)                 | 301                     |
| HTTP requests measured                     | 300                     |
| Documents sent (total)                     | 301                     |
| Bytes sent (total)                         | 2.35 MiB                |
| Measured bytes sent                        | 2.34 MiB                |
| Measured chars sent                        | 2457600                 |
| Measured time                              | 58.76 sec               |
| Throughput (measured MiB/s)                | 0.039889 MiB/s          |
| Wall time (total)                          | 58.79 sec               |
| Total files (input)                        | 10                      |
| Files touched                              | 1                       |
| Files With Pii                             | 1                       |
| Total Matches                              | 8523                    |
| Documents errored                          | 0                       |
| First error                                |                         |
+--------------------------------------------+-------------------------+


# CPU
docker run -d --name phi4 \
  --ipc=host \
  -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HF_TOKEN="$HF_TOKEN" \
  vllm/vllm-openai:latest \
  microsoft/phi-4 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --host 0.0.0.0 --port 8000

# make sure model is already loaded, 
docker ps <runnng container id>

python .\phi4_benchmark.py `
  --endpoint http://10.0.0.9:8000 `
  --model microsoft/phi-4 `
  --input ./out `
  --chunk-kb 4 `
  --max-requests 4 `
  --parallelism 8 `
  --max-http-requests 1 `
  --warmup-http-requests 1 `
  --max-tokens 512



python .\phi4_benchmark_with_output.py `
  --endpoint http://10.0.0.9:8000 `
  --model microsoft/phi-4 `
  --input ./out `
  --chunk-kb 4 `
  --max-requests 4 `
  --parallelism 8 `
  --max-http-requests 1 `
  --warmup-http-requests 1 `
  --max-tokens 512 `
  --verbose
