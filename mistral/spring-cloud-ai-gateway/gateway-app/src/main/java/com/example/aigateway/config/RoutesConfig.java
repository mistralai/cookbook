package com.example.aigateway.config;

import io.github.resilience4j.circuitbreaker.CircuitBreakerConfig;
import io.github.resilience4j.timelimiter.TimeLimiterConfig;
import java.time.Duration;
import org.springframework.cloud.circuitbreaker.resilience4j.ReactiveResilience4JCircuitBreakerFactory;
import org.springframework.cloud.circuitbreaker.resilience4j.Resilience4JConfigBuilder;
import org.springframework.cloud.client.circuitbreaker.Customizer;
import org.springframework.cloud.gateway.config.HttpClientProperties;
import org.springframework.cloud.gateway.route.RouteLocator;
import org.springframework.cloud.gateway.route.builder.RouteLocatorBuilder;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration
public class RoutesConfig {

    public static final String CIRCUIT_BREAKER = "mistral";

    /** One route. The six governance filters are global filters, so they apply to it without being listed here. */
    @Bean
    RouteLocator routes(RouteLocatorBuilder builder, GatewayProperties properties) {
        return builder.routes()
                .route("mistral-api", route -> route
                        .path(properties.upstream().path())
                        .filters(filters -> filters.circuitBreaker(breaker -> breaker
                                .setName(CIRCUIT_BREAKER)
                                .setFallbackUri("forward:/fallback")
                                // By default only exceptions count as failures. A 429 from Mistral is not one:
                                // it goes back to the client as is.
                                .addStatusCode("500")
                                .addStatusCode("502")
                                .addStatusCode("503")
                                .addStatusCode("504")))
                        .uri(properties.upstream().baseUrl()))
                .build();
    }

    /**
     * Resilience4j adds a time limiter with a default of one second, which would cut most LLM calls.
     * Keep it just above Netty's response timeout, so that Netty reports the timeout first.
     */
    @Bean
    Customizer<ReactiveResilience4JCircuitBreakerFactory> circuitBreakerDefaults(
            GatewayProperties properties, HttpClientProperties httpClient) {
        GatewayProperties.CircuitBreaker settings = properties.circuitBreaker();
        Duration timeLimit = httpClient.getResponseTimeout().plusSeconds(5);
        return factory -> factory.configureDefault(id -> new Resilience4JConfigBuilder(id)
                .circuitBreakerConfig(CircuitBreakerConfig.custom()
                        .slidingWindowSize(settings.slidingWindowSize())
                        .minimumNumberOfCalls(settings.minimumCalls())
                        .failureRateThreshold(settings.failureRateThreshold())
                        .waitDurationInOpenState(settings.openDuration())
                        .build())
                .timeLimiterConfig(TimeLimiterConfig.custom().timeoutDuration(timeLimit).build())
                .build());
    }
}
