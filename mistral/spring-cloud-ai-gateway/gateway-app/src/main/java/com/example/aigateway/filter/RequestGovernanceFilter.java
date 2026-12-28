package com.example.aigateway.filter;

import com.example.aigateway.config.GatewayProperties;
import java.util.Locale;
import java.util.Set;
import java.util.regex.Pattern;
import org.springframework.cloud.gateway.filter.GatewayFilter;
import org.springframework.cloud.gateway.filter.GatewayFilterChain;
import org.springframework.cloud.gateway.filter.GlobalFilter;
import org.springframework.cloud.gateway.filter.factory.rewrite.ModifyRequestBodyGatewayFilterFactory;
import org.springframework.core.Ordered;
import org.springframework.core.io.buffer.DataBufferLimitException;
import org.springframework.http.HttpMethod;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Component;
import org.springframework.web.server.ServerWebExchange;
import reactor.core.publisher.Mono;
import tools.jackson.core.JacksonException;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;
import tools.jackson.databind.node.ObjectNode;

/**
 * Position 4: masks personal data, chooses the model and checks it against the allowlist, in one pass over the body.
 *
 * <p>The rewrite is delegated to Spring Cloud Gateway's ModifyRequestBody, which replaces the Content-Length of the
 * original body with that of the new one. A stale Content-Length would truncate the body, or leave the upstream
 * waiting for bytes that never come.
 */
@Component
public class RequestGovernanceFilter implements GlobalFilter, Ordered {

    /** A model name for clients whose SDK requires one: it lets the gateway choose. */
    private static final String AUTO = "auto";
    private static final Set<HttpMethod> WITH_BODY = Set.of(HttpMethod.POST, HttpMethod.PUT, HttpMethod.PATCH);

    // The quantifiers are bounded: on a prompt of several megabytes, an unbounded one takes quadratic time.
    private static final Pattern EMAIL = Pattern.compile(
            "[\\p{L}\\p{N}._%+-]{1,64}+@[\\p{L}\\p{N}-]{1,63}+(?:\\.[\\p{L}\\p{N}-]{1,63}+){1,8}+");
    private static final Pattern PHONE = Pattern.compile(
            // International, 8 to 15 digits: +33 6 12 34 56 78, +1 (555) 123-4567
            "\\+(?=(?:[ .()-]{0,2}\\d){8,15})\\d{1,3}(?:[ .-]?\\(?\\d{1,4}\\)?){2,6}(?!\\d)"
            // North American: (555) 123-4567, 555-123-4567
            + "|(?<!\\d)(?:\\(\\d{3}\\) ?|\\d{3}[ .-])\\d{3}[ .-]\\d{4}(?!\\d)"
            // French: 06 12 34 56 78, 0612345678
            + "|(?<!\\d)0[1-9](?:[ .-]?\\d{2}){4}(?!\\d)");

    private final GatewayProperties properties;
    private final JsonMapper json;
    private final ErrorResponses errors;
    private final GatewayFilter rewriteBody;

    RequestGovernanceFilter(GatewayProperties properties, JsonMapper json, ErrorResponses errors,
            ModifyRequestBodyGatewayFilterFactory modifyRequestBody) {
        this.properties = properties;
        this.json = json;
        this.errors = errors;
        this.rewriteBody = modifyRequestBody.apply(new ModifyRequestBodyGatewayFilterFactory.Config()
                .setRewriteFunction(byte[].class, byte[].class,
                        (exchange, body) -> Mono.fromCallable(() -> govern(exchange, body))));
    }

    @Override
    public Mono<Void> filter(ServerWebExchange exchange, GatewayFilterChain chain) {
        // All the teams share one Mistral account: without this, one could delete the files or the models of another.
        if (exchange.getRequest().getMethod() == HttpMethod.DELETE) {
            return errors.reject(exchange, HttpStatus.METHOD_NOT_ALLOWED, "method_not_allowed",
                    "The gateway does not forward DELETE requests.");
        }
        if (!WITH_BODY.contains(exchange.getRequest().getMethod())) {
            return chain.filter(exchange);
        }
        // A body the gateway cannot read would skip every rule below, so it does not go through.
        MediaType contentType = exchange.getRequest().getHeaders().getContentType();
        if (contentType == null || !contentType.isCompatibleWith(MediaType.APPLICATION_JSON)) {
            return errors.reject(exchange, HttpStatus.UNSUPPORTED_MEDIA_TYPE, "unsupported_media_type",
                    "The gateway only accepts application/json request bodies.");
        }
        return rewriteBody.filter(exchange, chain)
                .onErrorResume(RejectedRequest.class,
                        e -> errors.reject(exchange, HttpStatus.BAD_REQUEST, e.code, e.getMessage()))
                .onErrorResume(DataBufferLimitException.class,
                        e -> errors.reject(exchange, HttpStatus.CONTENT_TOO_LARGE, "request_too_large",
                                "The request body exceeds the size limit of the gateway."));
    }

    private byte[] govern(ServerWebExchange exchange, byte[] body) {
        ObjectNode request = parse(body);
        String model = chooseModel(request, exchange.getRequest().getHeaders().getFirst(GatewayExchange.COMPLEXITY_HEADER));
        if (!properties.allowedModels().contains(model)) {
            throw new RejectedRequest("model_not_allowed",
                    "This model is not allowed. Allowed models: " + properties.allowedModels());
        }
        GatewayExchange.model(exchange, model);
        request.put("model", model);
        maskMessages(request.path("messages"));
        return json.writeValueAsBytes(request);
    }

    private ObjectNode parse(byte[] body) {
        try {
            if (body != null && json.readTree(body) instanceof ObjectNode request) {
                return request;
            }
        } catch (JacksonException e) {
            // Not chained: Jackson quotes the body in its message, and the body contains the prompt.
        }
        throw new RejectedRequest("invalid_json", "The request body must be a JSON object.");
    }

    private String chooseModel(ObjectNode request, String complexity) {
        String requested = request.path("model").asString("");
        boolean explicit = !requested.isBlank() && !requested.equals(AUTO);
        String routed = null;
        if (complexity != null) {
            routed = properties.routing().complexity().get(complexity.trim().toLowerCase(Locale.ROOT));
            if (routed == null) {
                throw new RejectedRequest("invalid_complexity",
                        "X-Complexity must be one of " + properties.routing().complexity().keySet() + ".");
            }
        }
        if (routed != null && (!explicit || properties.routing().overrideExplicitModel())) {
            return routed;
        }
        if (!explicit) {
            throw new RejectedRequest("model_required", "Set \"model\" in the body, or send the X-Complexity header.");
        }
        return requested;
    }

    /** The content of a message is either a string or a list of parts, of which only the text ones are masked. */
    private static void maskMessages(JsonNode messages) {
        for (JsonNode message : messages) {
            maskField(message, "content");
            for (JsonNode part : message.path("content")) {
                maskField(part, "text");
            }
        }
    }

    private static void maskField(JsonNode node, String field) {
        if (node instanceof ObjectNode object && object.path(field).isString()) {
            object.put(field, mask(object.path(field).stringValue()));
        }
    }

    static String mask(String text) {
        String withoutEmails = EMAIL.matcher(text).replaceAll("[EMAIL_REDACTED]");
        return PHONE.matcher(withoutEmails).replaceAll("[PHONE_REDACTED]");
    }

    @Override
    public int getOrder() {
        return GatewayExchange.REQUEST_GOVERNANCE_ORDER;
    }

    private static final class RejectedRequest extends RuntimeException {

        private final String code;

        RejectedRequest(String code, String message) {
            super(message);
            this.code = code;
        }
    }
}
