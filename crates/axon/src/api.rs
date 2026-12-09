//! Axon's JSON API routes.

use crate::{
    engine::{Engine, GenerateError},
    generation::GenerateRequest,
    http::{Request, Response, Status},
};

/// Routes one HTTP request to the generation API.
pub fn route(engine: &Engine, request: Request) -> Response {
    let path = request.target.split('?').next().unwrap_or_default();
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
    match engine.submit(request).and_then(|ticket| ticket.finish()) {
        Ok(result) => Response::json(Status::Ok, &result).expect("generation is JSON serializable"),
        Err(error) => generation_error(error),
    }
}

fn generation_error(error: GenerateError) -> Response {
    let (status, code) = match error {
        GenerateError::Invalid(_) => (Status::BadRequest, "invalid_request"),
        GenerateError::QueueFull => (Status::ServiceUnavailable, "queue_full"),
        GenerateError::Stopped => (Status::ServiceUnavailable, "worker_stopped"),
        GenerateError::Inference(_) => (Status::InternalServerError, "inference_failed"),
    };
    Response::error(status, code, error.to_string())
}
