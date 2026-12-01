package com.example.assistant;

import java.time.Duration;
import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

import tools.jackson.databind.JsonNode;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.http.HttpHeaders;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;

/**
 * The agent runs in Mistral AI Studio: each conversation is a durable session there, and each message a turn.
 * The back-end starts the turn, then reads the session's events until the turn ends.
 */
@Component
@ConditionalOnProperty(name = "assistant.mode", havingValue = "studio")
public class StudioAssistant implements Assistant {

    /** Where a conversation stands in AI Studio: its session, and how far its events were read. */
    private record Conversation(String sessionId, String cursor) {}

    private final RestClient http;
    private final String agentName;
    private final Duration timeout;
    // Demo store: in memory. In production, keep the session ID with the conversation, in the database.
    private final Map<String, Conversation> conversations = new ConcurrentHashMap<>();

    public StudioAssistant(RestClient.Builder builder,
            @Value("${assistant.studio.base-url:https://api.mistral.ai}") String baseUrl,
            @Value("${spring.ai.mistralai.api-key}") String apiKey,
            @Value("${assistant.studio.agent-name}") String agentName,
            @Value("${assistant.studio.timeout:PT5M}") Duration timeout) {
        this.http = builder.baseUrl(baseUrl + "/v2/agents")
                .defaultHeader(HttpHeaders.AUTHORIZATION, "Bearer " + apiKey)
                .build();
        this.agentName = agentName;
        this.timeout = timeout;
    }

    @Override
    public String reply(String conversationId, String message) {
        List<Map<String, String>> content = List.of(Map.of("type", "text", "text", message));
        Conversation conversation = conversations.get(conversationId);
        String turnId;
        if (conversation == null) {
            // First message: open a session on the agent, with this message as its first turn.
            JsonNode started = http.post().uri("/sessions")
                    .body(Map.of(
                            "idempotency_key", UUID.randomUUID().toString(),
                            "agent_name", agentName,
                            "session_protocol", "session_v1",
                            "initial_turn", Map.of("message", content)))
                    .retrieve().body(JsonNode.class);
            conversation = new Conversation(started.at("/agent_session/agent_session_id").asString(), null);
            turnId = started.at("/initial_turn/id").asString();
        } else {
            // Next messages: a new turn in the same session; AI Studio keeps the history.
            JsonNode turn = http.post().uri("/sessions/{id}/turn/start", conversation.sessionId())
                    .body(Map.of(
                            "idempotency_key", UUID.randomUUID().toString(),
                            "source", "agents_sdk",
                            "message", content))
                    .retrieve().body(JsonNode.class);
            turnId = turn.at("/turn/id").asString();
        }
        return awaitAnswer(conversationId, conversation, turnId);
    }

    /** Reads the session's events from where we left off, until this turn ends, and returns its answer. */
    private String awaitAnswer(String conversationId, Conversation conversation, String turnId) {
        String cursor = conversation.cursor();
        Instant deadline = Instant.now().plus(timeout);
        while (Instant.now().isBefore(deadline)) {
            JsonNode page = history(conversation.sessionId(), cursor);
            for (JsonNode event : page.path("events")) {
                cursor = event.path("sequence").asString();
                JsonNode payload = event.at("/event/payload");
                JsonNode turn = payload.path("turn");
                if ("turn_terminated".equals(payload.path("type").asString())
                        && turnId.equals(turn.path("id").asString())) {
                    conversations.put(conversationId, new Conversation(conversation.sessionId(), cursor));
                    JsonNode termination = turn.path("termination");
                    if (!"completed".equals(termination.path("outcome").asString())) {
                        throw new IllegalStateException("The turn ended without an answer: " + termination);
                    }
                    StringBuilder answer = new StringBuilder();
                    for (JsonNode block : termination.path("output")) {
                        answer.append(block.path("text").asString(""));
                    }
                    return answer.toString();
                }
            }
            if (page.path("events").isEmpty()) {
                pause();
            }
        }
        throw new IllegalStateException("No answer within " + timeout + " in session " + conversation.sessionId());
    }

    private JsonNode history(String sessionId, String cursor) {
        return http.get()
                .uri(uri -> cursor == null
                        ? uri.path("/sessions/{id}/events/history").queryParam("limit", 200).build(sessionId)
                        : uri.path("/sessions/{id}/events/history").queryParam("limit", 200)
                                .queryParam("cursor", "{cursor}").build(sessionId, cursor))
                .retrieve().body(JsonNode.class);
    }

    private static void pause() {
        try {
            Thread.sleep(Duration.ofSeconds(1));
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException(e);
        }
    }
}
