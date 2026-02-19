docker pull mcr.microsoft.com/azure-cognitive-services/textanalytics/pii:latest


# GPU image
docker run --rm -it -p 5000:5000 --name pii-gpu --gpus all --memory 120g --cpus 28   \
-e CloudAI__InputUnicodeCharacterLimit=1102000 \
-e CloudAI__InputDataSettingsByAPI__V3__MaxBatchSize=200 \
-e CloudAI__PayloadUnicodeCharacterLimit=411524288 \
mcr.microsoft.com/azure-cognitive-services/textanalytics/pii:gpu \
Eula=accept \
Billing=https://anildwacognitivelanguage.cognitiveservices.azure.com/ \
ApiKey=${AZURE_CONTAINER_API_KEY}


docker run -dit -p 5000:5000 mcr.microsoft.com/azure-cognitive-services/textanalytics/pii:gpu -e eula=accept -e billing=https://anildwacognitivelanguage.cognitiveservices.azure.com/ -e apikey=${AZURE_CONTAINER_API_KEY}


#fp16 fix
docker run --rm -it -p 5000:5000 pii-gpu-fp16fix -e eula=accept -e billing=https://anildwacognitivelanguage.cognitiveservices.azure.com/ -e apikey=${AZURE_CONTAINER_API_KEY}

docker run --rm -it -p 5000:5000 --memory 8g --cpus 1 `
mcr.microsoft.com/azure-cognitive-services/textanalytics/pii:latest `
Eula=accept `
Billing=https://anildwacognitivelanguage.cognitiveservices.azure.com/ `
ApiKey=${AZURE_CONTAINER_API_KEY}

docker run -it -p 5000:5000 --memory 8g --cpus 6 `
mcr.microsoft.com/azure-cognitive-services/textanalytics/pii:latest `
Eula=accept `
Billing=https://anildwacognitivelanguage.cognitiveservices.azure.com/ `
ApiKey=${AZURE_CONTAINER_API_KEY}



docker run --rm -it -p 5000:5000 --memory 8g --cpus 8 `
-e CloudAI__InputUnicodeCharacterLimit=1102000 `
-e CloudAI__InputDataSettingsByAPI__V3__MaxBatchSize=200 `
-e CloudAI__PayloadUnicodeCharacterLimit=411524288 `
mcr.microsoft.com/azure-cognitive-services/textanalytics/pii:latest `
Eula=accept `
Billing=https://anildwacognitivelanguage.cognitiveservices.azure.com/ `
ApiKey=${AZURE_CONTAINER_API_KEY}


# linux

docker run -it -p 5000:5000 --name pii --memory 120g --cpus 32 \
 --ulimit nofile=262144:262144 \
-e CloudAI__InputUnicodeCharacterLimit=1102000 \
-e CloudAI__InputDataSettingsByAPI__V3__MaxBatchSize=200 \
-e CloudAI__PayloadUnicodeCharacterLimit=411524288 \
mcr.microsoft.com/azure-cognitive-services/textanalytics/pii:latest \
Eula=accept \
Billing=https://anildwacognitivelanguage.cognitiveservices.azure.com/ \
ApiKey=${AZURE_CONTAINER_API_KEY}

for i in 1 2 3 4; do
  docker run -d --rm --name "pii$i" -p $((5000+i)):5000 \
    --memory 120g --cpus 32 \
    --ulimit nofile=262144:262144 \
    mcr.microsoft.com/azure-cognitive-services/textanalytics/pii:latest \
    Eula=accept Billing=https://anildwacognitivelanguage.cognitiveservices.azure.com/
    ApiKey=${AZURE_CONTAINER_API_KEY} \
done 


# Linux with nginx

cat > /tmp/nginx.conf <<'EOF'
events {}

http {
  client_max_body_size 25m;

  upstream pii_upstream {
    least_conn;
    server 127.0.0.1:5001;
    server 127.0.0.1:5002;
    server 127.0.0.1:5003;
    server 127.0.0.1:5004;
    keepalive 256;
  }

  server {
    listen 5000;

    location / {
      proxy_http_version 1.1;
      proxy_set_header Connection "";
      proxy_connect_timeout 10s;
      proxy_send_timeout 600s;
      proxy_read_timeout 600s;
      send_timeout 600s;

      # optional but can help large JSON posts
      proxy_request_buffering off;

      proxy_pass http://pii_upstream;
    }
  }
}
EOF

docker stop pii-lb pii1 pii2 pii3 pii4

docker rm -f pii-lb pii1 pii2 pii3 pii4

# RUN nginx lb
./run_multiple_containers.sh
docker run -d --rm --name pii-lb --network host   -v /tmp/nginx.conf:/etc/nginx/nginx.conf:ro nginx:alpine



docker run -dit -p 5000:5000 --name pii --memory 4g --cpus 2 \
-e CloudAI__InputUnicodeCharacterLimit=1102000 \
-e CloudAI__InputDataSettingsByAPI__V3__MaxBatchSize=200 \
-e CloudAI__PayloadUnicodeCharacterLimit=411524288 \
mcr.microsoft.com/azure-cognitive-services/textanalytics/pii:latest \
Eula=accept \
Billing=https://anildwacognitivelanguage.cognitiveservices.azure.com/ \
ApiKey=${AZURE_CONTAINER_API_KEY}

docker run -dit -p 5001:5000 --name pii2 --memory 4g --cpus 2 \
-e CloudAI__InputUnicodeCharacterLimit=1102000 \
-e CloudAI__InputDataSettingsByAPI__V3__MaxBatchSize=200 \
-e CloudAI__PayloadUnicodeCharacterLimit=411524288 \
mcr.microsoft.com/azure-cognitive-services/textanalytics/pii:latest \
Eula=accept \
Billing=https://anildwacognitivelanguage.cognitiveservices.azure.com/ \
ApiKey=${AZURE_CONTAINER_API_KEY}


POST {Endpoint}/language/:analyze-text?api-version=2025-11-15-preview




https://learn.microsoft.com/en-us/azure/ai-services/language-service/concepts/model-lifecycle



https://learn.microsoft.com/en-us/azure/ai-services/language-service/personally-identifiable-information/concepts/entity-categories



python pii_benchmark.py `
  --endpoint http://localhost:5000 `
  --input .\out `
  --chunk-kb 10 `
  --max-requests 1 `
  --max-http-requests 1 `
  --parallelism 1 
  


python pii_benchmark.py `
  --endpoint http://10.0.0.9:5000 `
  --input .\out `
  --chunk-kb 10 `
  --max-requests 1 `
  --max-http-requests 1 `
  --docker-container great_tu `
  --parallelism 1 `
  --verbose 



# CPU Load Test

## Docker Run 

docker run -it -p 5001:5000 --name pii-cpu --memory 120g --cpus 32 \
 --ulimit nofile=262144:262144 \
-e CloudAI__InputUnicodeCharacterLimit=1102000 \
-e CloudAI__InputDataSettingsByAPI__V3__MaxBatchSize=200 \
-e CloudAI__PayloadUnicodeCharacterLimit=411524288 \
mcr.microsoft.com/azure-cognitive-services/textanalytics/pii:latest \
Eula=accept \
Billing=https://anildwacognitivelanguage.cognitiveservices.azure.com/ \
ApiKey=${AZURE_CONTAINER_API_KEY}


## Load test warm up
python pii_benchmark.py `
  --endpoint http://10.0.0.9:5001 `
  --input .\out `
  --chunk-kb 5 `
  --max-requests 1 `
  --max-http-requests 1 `
  --parallelism 1 `
  --verbose


## Full load
python pii_benchmark.py `
  --endpoint http://10.0.0.9:5001 `
  --input .\out `
  --chunk-kb 5 `
  --max-requests 10 `
  --max-http-requests 100 `
  --parallelism 20 `
  --verbose 

## PII Benchmark Metrics
+--------------------------------+-----------------------------------+
| Metric                         | Value                             |
+--------------------------------+-----------------------------------+
| PII container Memory           | unknown                           |
| PII container CPUs             | unknown                           |
| Parallelism (concurrent HTTP)  | 20                                |
| Docs per payload (documents[]) | 10                                |
| Per-doc limit (requested)      | 5120 chars (5 KiB)                |
| Per-doc limit (effective)      | 5120 chars (service cap 11125000) |
| Warmup HTTP requests           | 0                                 |
| HTTP requests sent (total)     | 100                               |
| HTTP requests measured         | 100                               |
| Documents sent (total)         | 1000                              |
| Bytes sent (total)             | 4.88 MiB                          |
| Measured bytes sent            | 4.88 MiB                          |
| Measured chars sent            | 5115502                           |
| Measured time                  | 120.49 sec                        |
| Throughput (measured MiB/s)    | 0.040489 MiB/s                    |
| Wall time (total)              | 120.50 sec                        |
| Total files (input)            | 10                                |
| Files touched                  | 2                                 |
| Files With Pii                 | 2                                 |
| Total Matches                  | 89814                             |
| Documents errored              | 0                                 |
| First error                    |                                   |
+--------------------------------+-----------------------------------+


# GPU Load Test

## Docker Run


docker stop pii-lb pii-gpu1 pii-gpu2 pii-gpu3 pii-gpu4

docker run --rm -it -p 5000:5000 --name pii-gpu --gpus all --memory 120g --cpus 28   \
-e CloudAI__InputUnicodeCharacterLimit=1102000 \
-e CloudAI__InputDataSettingsByAPI__V3__MaxBatchSize=200 \
-e CloudAI__PayloadUnicodeCharacterLimit=411524288 \
mcr.microsoft.com/azure-cognitive-services/textanalytics/pii:gpu \
Eula=accept \
Billing=https://anildwacognitivelanguage.cognitiveservices.azure.com/ \
ApiKey=${AZURE_CONTAINER_API_KEY}

## Load Test Warm up
python pii_benchmark.py `
  --endpoint http://10.0.0.9:5000 `
  --input .\out `
  --chunk-kb 10 `
  --max-requests 1 `
  --max-http-requests 1 `
  --docker-container pii-gpu `
  --parallelism 1 `
  --verbose 


## Full load
python pii_benchmark.py `
  --endpoint http://10.0.0.9:5000 `
  --input .\out `
  --chunk-kb 5 `
  --max-requests 10 `
  --max-http-requests 100 `
  --parallelism 20 `
  --verbose 


## PII Benchmark Metrics - GPU image
+--------------------------------+-----------------------------------+
| Metric                         | Value                             |
+--------------------------------+-----------------------------------+
| PII container Memory           | unknown                           |
| PII container CPUs             | unknown                           |
| Parallelism (concurrent HTTP)  | 20                                |
| Docs per payload (documents[]) | 10                                |
| Per-doc limit (requested)      | 5120 chars (5 KiB)                |
| Per-doc limit (effective)      | 5120 chars (service cap 11125000) |
| Warmup HTTP requests           | 0                                 |
| HTTP requests sent (total)     | 100                               |
| HTTP requests measured         | 100                               |
| Documents sent (total)         | 1000                              |
| Bytes sent (total)             | 4.88 MiB                          |
| Measured bytes sent            | 4.88 MiB                          |
| Measured chars sent            | 5115502                           |
| Measured time                  | 22.09 sec                         |
| Throughput (measured MiB/s)    | 0.220824 MiB/s                    |
| Wall time (total)              | 22.10 sec                         |
| Total files (input)            | 10                                |
| Files touched                  | 2                                 |
| Files With Pii                 | 2                                 |
| Total Matches                  | 89814                             |
| Documents errored              | 0                                 |
| First error                    |                                   |
+--------------------------------+-----------------------------------+