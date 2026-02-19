## Azure Cognitive Container VM BenchMark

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
  --verbose `





python pii_benchmark.py \
  --endpoint http://10.0.0.9:5000 \
  --input .\out \
  --chunk-kb 10 \
  --max-requests 1 
  --max-http-requests 1 \
  --docker-container awesome_curie \
  --parallelism 1 \