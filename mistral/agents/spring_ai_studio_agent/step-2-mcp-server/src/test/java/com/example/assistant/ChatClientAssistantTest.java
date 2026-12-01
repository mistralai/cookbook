package com.example.assistant;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.model.tool.ToolCallingChatOptions;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.context.TestConfiguration;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Primary;

/** Runs the ChatClient agent against a scripted model: no API key, no network. */
@SpringBootTest(properties = {"spring.ai.model.chat=none", "spring.ai.mistralai.api-key=unused", "assistant.mcp.token=test-token"})
class ChatClientAssistantTest {

    /** Asks for search_documents on a new question, then answers once the tool result is back. */
    static class ScriptedModel implements ChatModel {
        final List<Prompt> prompts = new ArrayList<>();

        @Override
        public ChatOptions getOptions() {
            return ToolCallingChatOptions.builder().build();
        }

        @Override
        public ChatResponse call(Prompt prompt) {
            prompts.add(prompt);
            Message last = prompt.getInstructions().getLast();
            AssistantMessage reply = last instanceof UserMessage
                    ? AssistantMessage.builder()
                            .content("")
                            .toolCalls(List.of(new AssistantMessage.ToolCall(
                                    "call-1", "function", "search_documents", "{\"query\": \"network\"}")))
                            .build()
                    : new AssistantMessage("DOC-1 and DOC-3 are about the network.");
            return new ChatResponse(List.of(new Generation(reply)));
        }
    }

    @TestConfiguration
    static class Config {
        @Bean
        @Primary
        ScriptedModel scriptedModel() {
            return new ScriptedModel();
        }
    }

    @Autowired
    ChatController controller;

    @Autowired
    ScriptedModel model;

    @Test
    void callsTheToolsAndKeepsTheConversation() {
        var first = controller.chat(new ChatController.ChatRequest(null, "Which documents are about the network?"));
        assertThat(first.answer()).isEqualTo("DOC-1 and DOC-3 are about the network.");

        // The second model call carried the tool's result, computed by DocumentService in process.
        Message toolResult = model.prompts.get(1).getInstructions().getLast();
        assertThat(toolResult).isInstanceOf(ToolResponseMessage.class);
        assertThat(((ToolResponseMessage) toolResult).getResponses().getFirst().responseData())
                .contains("DOC-1", "DOC-3")
                .doesNotContain("DOC-2");

        // A follow-up in the same conversation sends the earlier exchange to the model.
        controller.chat(new ChatController.ChatRequest(first.conversationId(), "Which one is the latest?"));
        List<Message> followUp = model.prompts.get(2).getInstructions();
        assertThat(followUp).anyMatch(m -> m.getText() != null
                && m.getText().contains("Which documents are about the network?"));
    }
}
