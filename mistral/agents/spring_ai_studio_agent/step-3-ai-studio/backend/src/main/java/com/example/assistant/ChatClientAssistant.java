package com.example.assistant;

import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.session.DefaultSessionService;
import org.springframework.ai.session.InMemorySessionRepository;
import org.springframework.ai.session.SessionService;
import org.springframework.ai.session.advisor.SessionAdvisors;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Component;

/** The agent runs inside the back-end: Spring AI's ChatClient calls the model and the tools within the request. */
@Component
@ConditionalOnProperty(name = "assistant.mode", havingValue = "chat-client", matchIfMissing = true)
public class ChatClientAssistant implements Assistant {

    static final String INSTRUCTIONS = """
            You help users find information in the application's documents.
            Search with one or two English keywords, read only the documents you need, then answer.
            Never invent a document or its content. Cite the document IDs you used.
            Answer in the user's language.""";

    private final ChatClient chatClient;

    public ChatClientAssistant(ChatClient.Builder builder, DocumentService documents) {
        // Demo store: in memory, lost on restart. Use spring-ai-starter-model-session-jdbc in production.
        SessionService sessions = DefaultSessionService.builder()
                .sessionRepository(InMemorySessionRepository.builder().build())
                .build();
        this.chatClient = builder
                .defaultSystem(INSTRUCTIONS)
                .defaultTools(documents)                                  // the @Tool methods
                .defaultAdvisors(SessionAdvisors.builder(sessions).build()) // the conversation's history
                .build();
    }

    @Override
    public String reply(String conversationId, String message) {
        return chatClient.prompt()
                .user(message)
                .advisors(SessionAdvisors.session(conversationId))
                .call()
                .content();
    }
}
