docker run --rm -it -p 5000:5000 --memory 8g --cpus 6 `
-e CloudAI__InputUnicodeCharacterLimit=1102000 `
-e CloudAI__InputDataSettingsByAPI__V3__MaxBatchSize=200 `
-e CloudAI__PayloadUnicodeCharacterLimit=411524288 `
mcr.microsoft.com/azure-cognitive-services/textanalytics/pii:latest `
Eula=accept `
Billing=${AZURE_BILLING_ENDPOINT} `
