package com.example.aigateway.filter;

import io.micrometer.core.instrument.MeterRegistry;
import java.util.LinkedHashMap;
import java.util.Map;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.server.reactive.ServerHttpResponse;
import org.springframework.stereotype.Component;
import org.springframework.web.server.ServerWebExchange;
import reactor.core.publisher.Mono;
import tools.jackson.databind.json.JsonMapper;

/** Rejects a request with a JSON error shaped like those of the API, and counts the rejection. */
@Component
public class ErrorResponses {

    private static final Logger log = LoggerFactory.getLogger(ErrorResponses.class);

    private final JsonMapper json;
    private final MeterRegistry meters;

    ErrorResponses(JsonMapper json, MeterRegistry meters) {
        this.json = json;
        this.meters = meters;
    }

    public static Map<String, Object> body(String code, String message, String requestId) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("object", "error");
        body.put("type", "gateway_error");
        body.put("code", code);
        body.put("message", message);
        body.put("param", null);
        body.put("request_id", requestId);
        return body;
    }

    Mono<Void> reject(ServerWebExchange exchange, HttpStatus status, String code, String message) {
        String team = GatewayExchange.team(exchange);
        meters.counter(TokenUsageMetricsFilter.REQUESTS, "team", team, "model", GatewayExchange.model(exchange),
                "status", String.valueOf(status.value())).increment();
        log.atInfo().addKeyValue("team", team).addKeyValue("status", status.value()).addKeyValue("code", code)
                .log("request rejected");

        ServerHttpResponse response = exchange.getResponse();
        response.setStatusCode(status);
        response.getHeaders().setContentType(MediaType.APPLICATION_JSON);
        byte[] bytes = json.writeValueAsBytes(body(code, message, GatewayExchange.requestId(exchange)));
        response.getHeaders().setContentLength(bytes.length);
        return response.writeWith(Mono.just(response.bufferFactory().wrap(bytes)));
    }
}
