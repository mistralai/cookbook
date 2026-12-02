package com.example.assistant;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.net.http.HttpRequest;
import java.util.Map;

import io.modelcontextprotocol.client.McpClient;
import io.modelcontextprotocol.client.McpSyncClient;
import io.modelcontextprotocol.client.transport.HttpClientStreamableHttpTransport;
import io.modelcontextprotocol.spec.McpSchema.CallToolRequest;
import io.modelcontextprotocol.spec.McpSchema.CallToolResult;
import io.modelcontextprotocol.spec.McpSchema.TextContent;
import io.modelcontextprotocol.spec.McpSchema.Tool;

import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.server.LocalServerPort;

/** Starts the application and calls its tools as any MCP client would, over Streamable HTTP. */
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT,
        properties = {"assistant.mcp.token=test-token", "spring.ai.mistralai.api-key=unused"})
class McpServerTest {

    @LocalServerPort
    int port;

    private McpSyncClient client(String token) {
        var transport = HttpClientStreamableHttpTransport.builder("http://localhost:" + port)
                .endpoint("/mcp")
                .requestBuilder(HttpRequest.newBuilder().header("Authorization", "Bearer " + token))
                .build();
        McpSyncClient client = McpClient.sync(transport).build();
        client.initialize();
        return client;
    }

    private static String text(CallToolResult result) {
        assertThat(result.isError()).isNotEqualTo(Boolean.TRUE);
        return ((TextContent) result.content().getFirst()).text();
    }

    @Test
    void publishesTheToolsAndRunsThem() {
        try (McpSyncClient client = client("test-token")) {
            assertThat(client.listTools().tools())
                    .extracting(Tool::name)
                    .containsExactlyInAnyOrder("search_documents", "get_document");

            assertThat(text(client.callTool(new CallToolRequest("search_documents", Map.of("query", "network")))))
                    .contains("DOC-1", "DOC-3")
                    .doesNotContain("DOC-2");
            assertThat(text(client.callTool(new CallToolRequest("get_document", Map.of("id", "DOC-2")))))
                    .contains("manager's approval");
        }
    }

    @Test
    void refusesAClientWithoutTheToken() {
        assertThatThrownBy(() -> client("wrong-token").close()).isInstanceOf(RuntimeException.class);
    }
}
