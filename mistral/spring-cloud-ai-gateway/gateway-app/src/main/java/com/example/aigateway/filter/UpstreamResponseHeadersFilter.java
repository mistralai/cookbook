package com.example.aigateway.filter;

import java.util.List;
import org.springframework.cloud.gateway.filter.headers.HttpHeadersFilter;
import org.springframework.http.HttpHeaders;
import org.springframework.stereotype.Component;
import org.springframework.web.server.ServerWebExchange;

/**
 * Decides which response headers of the upstream reach the client. The others describe the provider's own
 * infrastructure (cookies, proxies, account-wide quotas) and stop here.
 *
 * <p>It is an allowlist: a header that the provider adds tomorrow does not leak. Spring Cloud Gateway applies it
 * before it copies the headers to the response, so it does not touch those set by the gateway.
 */
@Component
class UpstreamResponseHeadersFilter implements HttpHeadersFilter {

    private static final String CORRELATION_ID_HEADER = "mistral-correlation-id";

    /** What a client needs to read the body, or to know when to retry. */
    private static final List<String> FORWARDED = List.of(
            HttpHeaders.CONTENT_TYPE,
            HttpHeaders.CONTENT_LENGTH,
            HttpHeaders.CONTENT_ENCODING,
            HttpHeaders.CONTENT_DISPOSITION,
            HttpHeaders.CACHE_CONTROL,
            HttpHeaders.RETRY_AFTER);

    @Override
    public HttpHeaders filter(HttpHeaders upstream, ServerWebExchange exchange) {
        // Kept for the logs: Mistral's support can find a request by this ID.
        String correlationId = upstream.getFirst(CORRELATION_ID_HEADER);
        if (correlationId != null) {
            GatewayExchange.upstreamId(exchange, correlationId);
        }
        HttpHeaders forwarded = new HttpHeaders();
        for (String name : FORWARDED) {
            List<String> values = upstream.get(name);
            if (values != null) {
                forwarded.addAll(name, values);
            }
        }
        return forwarded;
    }

    @Override
    public boolean supports(Type type) {
        return type == Type.RESPONSE;
    }
}
