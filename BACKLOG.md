# Synapse backlog

Items are ranked from highest priority within each section. Agents claim the lowest-numbered open item, one item per PR. Each PR is made of small working commits and is merged with a normal merge, never a squash. The milestone plan is in [ROADMAP.md](ROADMAP.md).

## Axon: inference server

Axon is a new crate in this repo that loads a GPT trained with Synapse and answers text-generation requests over HTTP. The API is simple custom JSON, batching is continuous from the start, and the HTTP server is written from scratch on std TCP, with no axum or hyper. Axon needs Synapse v1.0 first, so there is a trained GPT and a settled checkpoint format. The KV cache changes Synapse's GPT code, so it lands before the server work.

1. **KV cache (done).** Stores each layer's keys and values so every new token only computes its own attention. Done when cached and uncached generation match token for token on fixed prompts, and cached is faster.
2. **Load Synapse models (done).** Loads GPT weights and config from a Synapse checkpoint or export. Done when Axon and Synapse give the same logits for one fixed token sequence.
3. **Prompt tokenization (done).** Turns prompt text into token IDs with the same tokenizer Synapse trained with. Done when encoding then decoding a fixed string round-trips and matches Synapse.
4. **HTTP/1.1 server from scratch (done).** Accepts TCP connections, parses request line, headers and body, writes responses. Done when curl GET and POST get the right status and body, including keep-alive.
5. **JSON reader and writer (done).** Parses and writes the JSON bodies for requests and responses. Done when round-trip tests pass, and broken JSON returns a clear error.
6. **Generate endpoint (done).** POST with prompt and settings, returns generated text as JSON. Done when a fixed seed returns the same tokens as Synapse generate.
7. **Continuous batching scheduler (done).** Each token step, adds waiting requests to the running batch and removes finished ones. Done when a request that arrives mid-generation joins the batch and its output is correct.
8. **Per-request KV slots (done).** Gives each request its own cache space and frees it when the request ends. Done when a finished request's slot is reused and never leaks into the next request.
9. **Streaming responses (done).** Sends each token as it is generated with chunked transfer encoding. Done when `curl -N` shows tokens arriving one at a time.
10. **Sampling controls (done).** Temperature, top-k and seed in the request. Done when seeded requests repeat exactly, and settings match Synapse sampling.
11. **Limits and errors (done).** Max tokens, max context, queue limit, timeouts, JSON error format. Done when over-limit requests get a clear JSON error and slow clients are dropped.
12. **Health and stats endpoint (done).** Reports queue depth, active batch size and tokens per second. Done when reported counts match the scheduler in a test.
13. **Benchmarks (done).** Throughput and latency, one request at a time against continuous batching. Done when a benchmark prints both numbers for a fixed workload.
14. **Docs and demo (done).** README section, API reference, plain-English design doc, demo script. Done when someone can start the server and send a request from the README alone.
15. **Graceful shutdown (done).** Finishes in-flight requests before exiting on Ctrl+C. Done when a test sends Ctrl+C during generation and every request still gets its full answer.
