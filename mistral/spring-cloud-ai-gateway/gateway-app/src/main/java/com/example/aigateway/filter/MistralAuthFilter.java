package com.example.aigateway.filter;

import com.example.aigateway.config.GatewayProperties;
import org.springframework.cloud.gateway.filter.GatewayFilterChain;
import org.springframework.cloud.gateway.filter.GlobalFilter;
import org.springframework.core.Ordered;
import org.springframework.http.HttpHeaders;
import org.springframework.stereotype.Component;
import org.springframework.web.server.ServerWebExchange;
import reactor.core.publisher.Mono;

/** Position 5: swaps the internal credentials for the Mistral API key, the only place where that key is used. */
@Component
public class MistralAuthFilter implements GlobalFilter, Ordered {

    private final GatewayProperties properties;

    MistralAuthFilter(GatewayProperties properties) {
        this.properties = properties;
    }

    @Override
    public Mono<Void> filter(ServerWebExchange exchange, GatewayFilterChain chain) {
        return chain.filter(exchange.mutate().request(request -> request.headers(headers -> {
            headers.remove(GatewayExchange.INTERNAL_KEY_HEADER);
            headers.remove(GatewayExchange.TEAM_HEADER);
            headers.remove(GatewayExchange.COMPLEXITY_HEADER);
            headers.remove(HttpHeaders.COOKIE);
            // A compressed response would hide "usage" from the next filter, and its tokens would go uncounted.
            headers.remove(HttpHeaders.ACCEPT_ENCODING);
            // Replaces any Authorization header sent by the client.
            headers.setBearerAuth(properties.upstream().apiKey());
        })).build());
    }

    @Override
    public int getOrder() {
        return GatewayExchange.MISTRAL_AUTH_ORDER;
    }
}
