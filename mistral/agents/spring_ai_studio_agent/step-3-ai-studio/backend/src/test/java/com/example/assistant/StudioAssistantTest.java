package com.example.assistant;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.header;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.jsonPath;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.method;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.requestTo;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withSuccess;

import java.time.Duration;

import org.junit.jupiter.api.Test;
import org.springframework.http.HttpMethod;
import org.springframework.http.MediaType;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.web.client.RestClient;

/** Replays AI Studio's answers: a session with a first turn, then a second turn in the same session. */
class StudioAssistantTest {

    private static final String API = "https://api.example.test/v2/agents";

    private static String terminated(String sequence, String turnId, String answer) {
        return """
                {"events": [
                  {"sequence": "%s-a", "event": {"payload": {"type": "turn_started"}}},
                  {"sequence": "%s-b", "event": {"payload": {"type": "turn_terminated", "turn": {
                    "id": "%s", "status": "terminated",
                    "termination": {"outcome": "completed", "output": [{"type": "text", "text": "%s"}]}}}}}
                ]}""".formatted(sequence, sequence, turnId, answer);
    }

    @Test
    void opensASessionThenAddsTurnsToIt() {
        RestClient.Builder builder = RestClient.builder();
        MockRestServiceServer studio = MockRestServiceServer.bindTo(builder).build();
        var assistant = new StudioAssistant(builder, "https://api.example.test", "test-key",
                "documents-assistant", Duration.ofSeconds(5));

        studio.expect(requestTo(API + "/sessions"))
                .andExpect(method(HttpMethod.POST))
                .andExpect(header("Authorization", "Bearer test-key"))
                .andExpect(jsonPath("$.agent_name").value("documents-assistant"))
                .andExpect(jsonPath("$.initial_turn.message[0].text").value("Which documents are about the network?"))
                .andRespond(withSuccess("""
                        {"agent_session": {"agent_session_id": "s-1"}, "initial_turn": {"id": "t-1"}}""",
                        MediaType.APPLICATION_JSON));
        studio.expect(requestTo(API + "/sessions/s-1/events/history?limit=200"))
                .andRespond(withSuccess(terminated("1", "t-1", "DOC-1 and DOC-3."), MediaType.APPLICATION_JSON));

        studio.expect(requestTo(API + "/sessions/s-1/turn/start"))
                .andExpect(method(HttpMethod.POST))
                .andExpect(jsonPath("$.message[0].text").value("Which one is the latest?"))
                .andRespond(withSuccess("{\"turn\": {\"id\": \"t-2\", \"status\": \"running\"}}",
                        MediaType.APPLICATION_JSON));
        // The second read starts where the first one stopped.
        studio.expect(requestTo(API + "/sessions/s-1/events/history?limit=200&cursor=1-b"))
                .andRespond(withSuccess(terminated("2", "t-2", "DOC-3."), MediaType.APPLICATION_JSON));

        assertThat(assistant.reply("c-1", "Which documents are about the network?")).isEqualTo("DOC-1 and DOC-3.");
        assertThat(assistant.reply("c-1", "Which one is the latest?")).isEqualTo("DOC-3.");
        studio.verify();
    }
}
