package com.example.aigateway.config;

import jakarta.validation.Valid;
import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotEmpty;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Positive;
import jakarta.validation.constraints.PositiveOrZero;
import java.net.URI;
import java.time.Duration;
import java.util.Map;
import java.util.Set;
import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.boot.context.properties.bind.DefaultValue;
import org.springframework.validation.annotation.Validated;

/** The governance rules, bound from {@code ai-gateway.*}. An inconsistent configuration stops the startup. */
@Validated
@ConfigurationProperties("ai-gateway")
public record GatewayProperties(
        @NotNull @Valid Upstream upstream,
        @NotNull @Valid Quotas quotas,
        @NotEmpty Map<String, @Valid Team> teams,
        @NotNull @Valid Routing routing,
        @NotEmpty Set<String> allowedModels,
        @NotNull Map<String, @Valid Pricing> pricing,
        @NotNull @Valid CircuitBreaker circuitBreaker) {

    public GatewayProperties {
        if (allowedModels != null && routing != null && routing.complexity() != null) {
            routing.complexity().forEach((complexity, model) -> require(allowedModels.contains(model),
                    "routing.complexity." + complexity + " targets a model that is not in allowed-models: " + model));
        }
        if (allowedModels != null && pricing != null) {
            allowedModels.forEach(model -> require(pricing.containsKey(model), "pricing is missing for model " + model));
        }
    }

    private static void require(boolean condition, String message) {
        if (!condition) {
            throw new IllegalArgumentException("ai-gateway." + message);
        }
    }

    public record Upstream(@NotBlank String path, @NotNull URI baseUrl, @NotBlank String apiKey) {

        /** Leaves the key out, so that logging this object is harmless. */
        @Override
        public String toString() {
            return "Upstream[path=" + path + ", baseUrl=" + baseUrl + "]";
        }
    }

    public record Quotas(@NotNull Store store, @NotNull URI redisUrl, boolean allowWhenUnavailable) {

        public enum Store { MEMORY, REDIS }

        /** Leaves the URL out: it can hold the password of Redis. */
        @Override
        public String toString() {
            return "Quotas[store=" + store + ", allowWhenUnavailable=" + allowWhenUnavailable + "]";
        }
    }

    /** @param enabled set to false to suspend a team without deleting its key */
    public record Team(
            @NotBlank String apiKey,
            @Positive long requestsPerMinute,
            @Positive long tokensPerMinute,
            @DefaultValue("true") boolean enabled) {

        @Override
        public String toString() {
            return "Team[requestsPerMinute=" + requestsPerMinute + ", tokensPerMinute=" + tokensPerMinute
                    + ", enabled=" + enabled + "]";
        }
    }

    public record Routing(@NotEmpty Map<String, String> complexity, boolean overrideExplicitModel) {}

    /** Prices in USD per million tokens. */
    public record Pricing(@PositiveOrZero double input, @PositiveOrZero double output) {

        public double cost(long promptTokens, long completionTokens) {
            return (promptTokens * input + completionTokens * output) / 1_000_000;
        }
    }

    public record CircuitBreaker(
            @Positive int slidingWindowSize,
            @Positive int minimumCalls,
            @Min(1) @Max(100) float failureRateThreshold,
            @NotNull Duration openDuration) {}
}
