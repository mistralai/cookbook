package com.example.aigateway.filter;

import com.example.aigateway.config.GatewayProperties;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import org.springframework.cloud.gateway.filter.GatewayFilterChain;
import org.springframework.cloud.gateway.filter.GlobalFilter;
import org.springframework.core.Ordered;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Component;
import org.springframework.web.server.ServerWebExchange;
import reactor.core.publisher.Mono;

/** Position 2: authenticates the team. 401 for missing or wrong credentials, 403 for a suspended team. */
@Component
public class InternalAuthFilter implements GlobalFilter, Ordered {

    private final GatewayProperties properties;
    private final ErrorResponses errors;

    InternalAuthFilter(GatewayProperties properties, ErrorResponses errors) {
        this.properties = properties;
        this.errors = errors;
    }

    @Override
    public Mono<Void> filter(ServerWebExchange exchange, GatewayFilterChain chain) {
        HttpHeaders headers = exchange.getRequest().getHeaders();
        String teamId = headers.getFirst(GatewayExchange.TEAM_HEADER);
        String key = headers.getFirst(GatewayExchange.INTERNAL_KEY_HEADER);
        GatewayProperties.Team team = teamId == null ? null : properties.teams().get(teamId);

        // Same answer in every case, so that the response does not reveal which teams exist.
        if (team == null || key == null || !sameKey(team.apiKey(), key)) {
            return errors.reject(exchange, HttpStatus.UNAUTHORIZED, "invalid_credentials",
                    "Missing or invalid X-Team-Id and X-Internal-Api-Key headers.");
        }
        GatewayExchange.team(exchange, teamId);
        if (!team.enabled()) {
            return errors.reject(exchange, HttpStatus.FORBIDDEN, "team_suspended",
                    "Access is suspended for this team.");
        }
        return chain.filter(exchange);
    }

    /** Compares in constant time: String.equals stops at the first difference, which can be measured. */
    private static boolean sameKey(String expected, String actual) {
        return MessageDigest.isEqual(
                expected.getBytes(StandardCharsets.UTF_8), actual.getBytes(StandardCharsets.UTF_8));
    }

    @Override
    public int getOrder() {
        return GatewayExchange.INTERNAL_AUTH_ORDER;
    }
}
