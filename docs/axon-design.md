# How Axon serves a prompt

Axon loads the GPT configuration and weights from a Synapse `.syn`
checkpoint. The checkpoint reader skips optimizer moments to avoid holding
training state in memory. Axon uses Synapse's byte vocabulary and sampling
code. The model stays resident in one inference worker.

The HTTP server accepts connections using `std::net::TcpListener`. Each
connection has a bounded request parser, a read deadline, and a connection
worker. A worker can serve multiple HTTP/1.1 requests on the same
connection. The listener bounds the number of simultaneous connections.

The worker validates a prompt, then places it in a bounded waiting queue.
At the start of each token step, the inference worker fills available slots
from that queue. Newly admitted prompts enter alongside requests that
already produced part of their continuation. The model projects the new
tokens for all active requests together. Each request attends only to its
own history, and each has its own sampler state.

A slot keeps attention keys and values for every GPT layer. Prompt
evaluation fills the slot. Each later step appends the newest token's keys
and values. When a request finishes or loses its receiver, the worker
clears the slot's history and keeps its allocated memory for reuse.

The worker sends a token to the connection worker after each step. For
ordinary JSON responses, the connection worker collects the whole
continuation. For streaming responses, it writes and flushes one NDJSON
event per token. Socket writes run on connection workers, so a slow client
cannot stall inference for other connections.


On Ctrl+C, the listener stops accepting new connections and idle sockets
close. Requests already being served finish under their existing
deadlines. Axon waits for the connection workers, then closes the
generation queue and waits for the inference worker to exit.
