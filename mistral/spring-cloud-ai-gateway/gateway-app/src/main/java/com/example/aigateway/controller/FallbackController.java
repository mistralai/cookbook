package com.example.aigateway.controller;

import com.example.aigateway.filter.ErrorResponses;
import com.example.aigateway.filter.GatewayExchange;
import io.github.resilience4j.circuitbreaker.CallNotPermittedException;
import java.util.Map;
import java.util.concurrent.TimeoutException;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.cloud.gateway.support.ServerWebExchangeUtils;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;
import org.springframework.web.server.ServerWebExchange;

/** Where the circuit breaker sends a failed call. Tells the client what happened, without the internal details. */
@RestController
public class FallbackController {

    private static final Logger log = LoggerFactory.getLogger(FallbackController.class);

    @RequestMapping("/fallback")
    ResponseEntity<Map<String, Object>> fallback(ServerWebExchange exchange) {
        Throwable cause = exchange.getAttribute(ServerWebExchangeUtils.CIRCUITBREAKER_EXECUTION_EXCEPTION_ATTR);
        if (cause == null) {
            // Called directly rather than by the circuit breaker.
            return ResponseEntity.notFound().build();
        }
        log.atWarn().addKeyValue("cause", cause.getClass().getSimpleName()).log("upstream call failed");

        if (cause instanceof CallNotPermittedException) {
            return error(exchange, HttpStatus.SERVICE_UNAVAILABLE, "upstream_unavailable",
                    "The model provider is failing, and calls to it are paused. Retry later.");
        }
        if (cause instanceof TimeoutException || cause instanceof ResponseStatusException status
                && status.getStatusCode().isSameCodeAs(HttpStatus.GATEWAY_TIMEOUT)) {
            return error(exchange, HttpStatus.GATEWAY_TIMEOUT, "upstream_timeout",
                    "The model provider did not answer in time.");
        }
        return error(exchange, HttpStatus.BAD_GATEWAY, "upstream_error",
                "The model provider could not be reached, or returned an error.");
    }

    private static ResponseEntity<Map<String, Object>> error(
            ServerWebExchange exchange, HttpStatus status, String code, String message) {
        return ResponseEntity.status(status)
                .body(ErrorResponses.body(code, message, GatewayExchange.requestId(exchange)));
    }
}
