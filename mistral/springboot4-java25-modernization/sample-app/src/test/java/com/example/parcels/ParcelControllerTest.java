package com.example.parcels;

import static org.mockito.Mockito.verify;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import java.util.List;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.WebMvcTest;
import org.springframework.boot.test.mock.mockito.SpyBean;
import org.springframework.context.annotation.Import;
import org.springframework.test.web.servlet.MockMvc;

@WebMvcTest(ParcelController.class)
@Import(ParcelService.class)
class ParcelControllerTest {

    @Autowired
    private MockMvc mockMvc;

    @SpyBean
    private ParcelService parcelService;

    @Test
    void packsItemsInOrderWithAtMostThreePerParcel() throws Exception {
        mockMvc.perform(get("/api/parcels").param("items", "book,lamp,mug,pen").param("shipDate", "2026-03-02"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.length()").value(2))
                .andExpect(jsonPath("$[0].number").value(1))
                .andExpect(jsonPath("$[0].items.length()").value(3))
                .andExpect(jsonPath("$[0].items[0]").value("book"))
                .andExpect(jsonPath("$[1].number").value(2))
                .andExpect(jsonPath("$[1].items.length()").value(1))
                .andExpect(jsonPath("$[1].items[0]").value("pen"))
                .andExpect(jsonPath("$[1].shipDate").value("2026-03-02"));

        verify(parcelService).pack(List.of("book", "lamp", "mug", "pen"), "2026-03-02");
    }

    @Test
    void rejectsAnInvalidShippingDate() throws Exception {
        mockMvc.perform(get("/api/parcels").param("items", "book").param("shipDate", "tomorrow"))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.detail").value("Invalid shipping date: tomorrow"));
    }
}
