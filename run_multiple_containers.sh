#!/bin/bash

set -a
source .env
set +a

APIKEY="${AZURE_CONTAINER_API_KEY}"
BILLING="${AZURE_BILLING_ENDPOINT}"

for i in 1 2 3 4; do
  docker run -d --rm --name "pii$i" -p $((5000+i)):5000 \
    --memory 120g --cpus 32 \
    --ulimit nofile=262144:262144 \
    mcr.microsoft.com/azure-cognitive-services/textanalytics/pii:gpu \
    Eula=accept \
    Billing="$BILLING" \
    ApiKey="$APIKEY"
done