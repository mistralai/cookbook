package com.example.aigateway.filter;

import org.springframework.cloud.gateway.filter.NettyWriteResponseFilter;
import org.springframework.web.server.ServerWebExchange;

/** What the filters share: their order, the headers they read, and the attributes they leave on the exchange. */
public final class GatewayExchange {

    /**
     * The filters run at BASE + 1 to BASE + 6. The base is negative because NettyWriteResponseFilter, at order -1,
     * writes the response it was given: a filter that runs after it can no longer observe the response body.
     */
    private static final int BASE = NettyWriteResponseFilter.WRITE_RESPONSE_FILTER_ORDER - 10;

    static final int CORRELATION_ID_ORDER = BASE + 1;
    static final int INTERNAL_AUTH_ORDER = BASE + 2;
    static final int RATE_LIMIT_ORDER = BASE + 3;
    static final int REQUEST_GOVERNANCE_ORDER = BASE + 4;
    static final int MISTRAL_AUTH_ORDER = BASE + 5;
    static final int TOKEN_USAGE_METRICS_ORDER = BASE + 6;

    static final String REQUEST_ID_HEADER = "X-Request-Id";
    static final String TEAM_HEADER = "X-Team-Id";
    static final String INTERNAL_KEY_HEADER = "X-Internal-Api-Key";
    static final String COMPLEXITY_HEADER = "X-Complexity";

    private static final String REQUEST_ID = GatewayExchange.class.getName() + ".requestId";
    private static final String TEAM = GatewayExchange.class.getName() + ".team";
    private static final String MODEL = GatewayExchange.class.getName() + ".model";
    private static final String UPSTREAM_ID = GatewayExchange.class.getName() + ".upstreamId";

    private GatewayExchange() {}

    public static String requestId(ServerWebExchange exchange) {
        return exchange.getAttributeOrDefault(REQUEST_ID, "");
    }

    static void requestId(ServerWebExchange exchange, String requestId) {
        exchange.getAttributes().put(REQUEST_ID, requestId);
    }

    /** The authenticated team. Never the raw header, which anyone can fill with anything. */
    static String team(ServerWebExchange exchange) {
        return exchange.getAttributeOrDefault(TEAM, "unknown");
    }

    static void team(ServerWebExchange exchange, String team) {
        exchange.getAttributes().put(TEAM, team);
    }

    /** The model that passed the allowlist, or "none". Safe to use as a metric tag. */
    static String model(ServerWebExchange exchange) {
        return exchange.getAttributeOrDefault(MODEL, "none");
    }

    static void model(ServerWebExchange exchange, String model) {
        exchange.getAttributes().put(MODEL, model);
    }

    /** The ID that the upstream gave to the call, or an empty string if it did not answer. */
    static String upstreamId(ServerWebExchange exchange) {
        return exchange.getAttributeOrDefault(UPSTREAM_ID, "");
    }

    static void upstreamId(ServerWebExchange exchange, String upstreamId) {
        exchange.getAttributes().put(UPSTREAM_ID, upstreamId);
    }
}
