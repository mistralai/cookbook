package com.example.aigateway.filter;

import io.micrometer.context.ContextRegistry;
import java.util.UUID;
import java.util.regex.Pattern;
import org.slf4j.MDC;
import org.springframework.cloud.gateway.filter.GatewayFilterChain;
import org.springframework.cloud.gateway.filter.GlobalFilter;
import org.springframework.core.Ordered;
import org.springframework.stereotype.Component;
import org.springframework.web.server.ServerWebExchange;
import reactor.core.publisher.Mono;

/** Position 1: gives every request an ID, found in the logs, the upstream call and the response. */
@Component
public class CorrelationIdFilter implements GlobalFilter, Ordered {

    private static final String LOG_KEY = "requestId";
    /** A client-supplied ID ends up in the logs, so anything unusual is replaced. */
    private static final Pattern SAFE_ID = Pattern.compile("[A-Za-z0-9._-]{1,128}");

    CorrelationIdFilter() {
        // A reactive request hops between threads, so MDC.put alone would lose the ID or leak it to another
        // request. Reactor copies the value from its own context into the MDC through this accessor.
        ContextRegistry.getInstance().registerThreadLocalAccessor(LOG_KEY,
                () -> MDC.get(LOG_KEY), value -> MDC.put(LOG_KEY, value), () -> MDC.remove(LOG_KEY));
    }

    @Override
    public Mono<Void> filter(ServerWebExchange exchange, GatewayFilterChain chain) {
        String received = exchange.getRequest().getHeaders().getFirst(GatewayExchange.REQUEST_ID_HEADER);
        String requestId = received != null && SAFE_ID.matcher(received).matches()
                ? received
                : UUID.randomUUID().toString();
        GatewayExchange.requestId(exchange, requestId);

        // Set at commit time, to replace an ID that the upstream may have sent rather than add a second one.
        exchange.getResponse().beforeCommit(() -> {
            exchange.getResponse().getHeaders().set(GatewayExchange.REQUEST_ID_HEADER, requestId);
            return Mono.empty();
        });
        ServerWebExchange forwarded = exchange.mutate()
                .request(request -> request.headers(headers -> headers.set(GatewayExchange.REQUEST_ID_HEADER, requestId)))
                .build();
        return chain.filter(forwarded).contextWrite(context -> context.put(LOG_KEY, requestId));
    }

    @Override
    public int getOrder() {
        return GatewayExchange.CORRELATION_ID_ORDER;
    }
}
