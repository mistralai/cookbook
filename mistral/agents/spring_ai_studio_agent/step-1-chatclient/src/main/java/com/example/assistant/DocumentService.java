package com.example.assistant;

import java.time.LocalDate;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.Function;
import java.util.stream.Collectors;

import org.springframework.ai.tool.annotation.Tool;
import org.springframework.ai.tool.annotation.ToolParam;
import org.springframework.stereotype.Service;

/** An ordinary business service: a small catalogue of documents. Only the annotations are for the agent. */
@Service
public class DocumentService {

    public record Document(String id, String title, LocalDate date, List<String> tags, String text) {}

    public record DocumentSummary(String id, String title, LocalDate date, List<String> tags) {}

    private final Map<String, Document> documents = List.of(
            new Document("DOC-1", "Network maintenance window", LocalDate.of(2026, 11, 2),
                    List.of("operations", "network"),
                    "The core network is down for maintenance on Saturday from 22:00 to 02:00."),
            new Document("DOC-2", "New expense policy", LocalDate.of(2026, 11, 9),
                    List.of("finance", "policy"),
                    "Expenses above 500 euros now need a manager's approval before purchase."),
            new Document("DOC-3", "Quarterly network capacity report", LocalDate.of(2026, 11, 16),
                    List.of("operations", "network", "report"),
                    "Peak traffic grew by a third over the quarter; two links reach 80% at peak."),
            new Document("DOC-4", "Onboarding checklist", LocalDate.of(2026, 11, 23),
                    List.of("people", "policy"),
                    "New staff get an account, a laptop and a security briefing in their first week."))
            .stream()
            .collect(Collectors.toMap(Document::id, Function.identity()));

    @Tool(name = "search_documents",
            description = "Search the documents whose title, text or tags contain a word; returns their IDs, titles, dates and tags")
    public List<DocumentSummary> search(@ToolParam(description = "One English word to look for, such as 'network'; the documents are in English") String query) {
        String word = query.toLowerCase(Locale.ROOT);
        return documents.values().stream()
                .filter(d -> (d.title() + " " + d.text() + " " + d.tags()).toLowerCase(Locale.ROOT).contains(word))
                .sorted((a, b) -> a.id().compareTo(b.id()))
                .map(d -> new DocumentSummary(d.id(), d.title(), d.date(), d.tags()))
                .toList();
    }

    @Tool(name = "get_document", description = "Return a document's full text from its ID, such as DOC-1")
    public Document get(@ToolParam(description = "The document's ID") String id) {
        Document document = documents.get(id);
        if (document == null) {
            throw new IllegalArgumentException("No document " + id);
        }
        return document;
    }
}
