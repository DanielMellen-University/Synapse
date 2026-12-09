//! Axon's JSON API routes.

use std::io;

use crate::{
    engine::{Engine, GenerateError, Ticket},
    generation::GenerateRequest,
    http::{Request, Response, Status},
    tokenizer::StreamDecoder,
};

/// Routes one HTTP request to the generation API.
pub fn route(engine: &Engine, request: Request) -> Response {
    let path = request.target.split('?').next().unwrap_or_default();
    if matches!(path, "/health" | "/stats") {
        if request.method != "GET" {
            return Response::error(
                Status::MethodNotAllowed,
                "method_not_allowed",
                "use GET for health and stats",
            );
        }
        let stats = engine.stats();
        return Response::json(Status::Ok, &stats).expect("scheduler stats are JSON serializable");
    }
    if path != "/generate" {
        return Response::error(Status::NotFound, "not_found", "route not found");
    }
    if request.method != "POST" {
        return Response::error(
            Status::MethodNotAllowed,
            "method_not_allowed",
            "use POST /generate",
        );
    }
    let request = match request.json::<GenerateRequest>() {
        Ok(request) => request,
        Err(response) => return response,
    };
    let stream = request.stream;
    let ticket = match engine.submit(request) {
        Ok(ticket) => ticket,
        Err(error) => return generation_error(error),
    };
    if stream {
        return Response::chunked(Status::Ok, "application/x-ndjson", stream_events(ticket));
    }
    match ticket.finish() {
        Ok(result) => Response::json(Status::Ok, &result).expect("generation is JSON serializable"),
        Err(error) => generation_error(error),
    }
}

fn stream_events(mut ticket: Ticket) -> impl Iterator<Item = io::Result<Vec<u8>>> {
    let mut decoder = Some(StreamDecoder::default());
    std::iter::from_fn(move || {
        let text = decoder.as_mut()?;
        let event = match ticket.next() {
            Some(Ok(token_id)) => {
                let byte = u8::try_from(token_id).expect("engine requires the byte vocabulary");
                serde_json::json!({ "token_id": token_id, "text": text.push(byte) })
            }
            Some(Err(error)) => {
                decoder = None;
                let (_, code) = generation_status(&error);
                serde_json::json!({ "error": { "code": code, "message": error.to_string() } })
            }
            None => {
                let text = decoder.take().expect("active stream").finish();
                serde_json::json!({ "done": true, "text": text })
            }
        };
        Some(
            serde_json::to_vec(&event)
                .map(|mut bytes| {
                    bytes.push(b'\n');
                    bytes
                })
                .map_err(io::Error::other),
        )
    })
}

fn generation_status(error: &GenerateError) -> (Status, &'static str) {
    match error {
        GenerateError::Invalid(synapse::TensorError::ContextLength { .. }) => {
            (Status::PayloadTooLarge, "context_limit")
        }
        GenerateError::TokenLimit { .. } => (Status::PayloadTooLarge, "token_limit"),
        GenerateError::Invalid(_) => (Status::BadRequest, "invalid_request"),
        GenerateError::Timeout => (Status::RequestTimeout, "generation_timeout"),
        GenerateError::QueueFull => (Status::ServiceUnavailable, "queue_full"),
        GenerateError::Stopped => (Status::ServiceUnavailable, "worker_stopped"),
        GenerateError::Inference(_) => (Status::InternalServerError, "inference_failed"),
    }
}

fn generation_error(error: GenerateError) -> Response {
    let (status, code) = generation_status(&error);
    Response::error(status, code, error.to_string())
}
